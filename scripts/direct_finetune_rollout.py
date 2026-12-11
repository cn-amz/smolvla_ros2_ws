"""Single PyTorch model, unchanged physical IPC; new on-policy noise protocol."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
from multiprocessing import Pipe
import shutil
import signal
import subprocess
import sys
import time
import traceback
import hashlib

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'rl'),str(ROOT/'scripts'),str(ROOT.parent/'gello_teleop')]
import numpy as np
import torch
from PIL import Image
from banana_direct.pytorch_policy import OriginalSmolVLAPolicy
from banana_finetune.training import load_overlay,sha,configure_language,LANGUAGE_PROTOCOLS
from banana_finetune.objectives import transition_reward,mc_returns
from banana_residual.core import LiftTask,ResidualLimiter,SCALE
from banana_residual.ipc import DeadlineConnection,RemotePhysicsError,RemoteWorkerError,cleanup_process_group
from banana_residual.seeds import validate_seed_pool
from rl_probe.contracts import schedule_actions,rtc_leftover
from verify_direct_checkpoint import CHECKPOINT,ASSETS,write,verification_identity,offline_evidence_gate
from checkpoint_resources import POWER

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',required=True)
    parser.add_argument('--noise-protocol',choices=['legacy-fixed','iid-decision-v1'],default='iid-decision-v1')
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--language-protocol',choices=LANGUAGE_PROTOCOLS,default='deployment-v1')
    parser.add_argument('--repeat-reference',type=Path)
    args=parser.parse_args()
    seeds=validate_seed_pool(args.seeds)
    if any(s not in list(range(101,109))+list(range(301,317)) for s in seeds):
        raise ValueError('Only explicit development/train noise seeds allowed')
    if args.output.exists():raise FileExistsError(args.output)
    if POWER.read_text().strip()!='on':raise RuntimeError('GPU power/control must be on')
    def interrupted(signum,frame):raise KeyboardInterrupt('Owned fine-tune rollout interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    args.output.mkdir(parents=True)
    output=args.output.resolve()
    identity=verification_identity()
    offline=ROOT/'docs/reinforcement-learning/evidence/20261006-checkpoint-validation/offline-final'
    if not offline_evidence_gate(json.loads((offline/'alignment.json').read_text()),
                                 json.loads((offline/'gradient-check.json').read_text()),identity):
        raise RuntimeError('Original offline identity/gradient evidence changed')
    source_paths=list(map(Path,identity['sources_sha256']))
    old_sources=ROOT/'docs/reinforcement-learning/evidence/20261006-checkpoint-validation-recovery/pytorch/source-sha256.json'
    source_paths+=list(map(Path,json.loads(old_sources.read_text())))
    source_paths+=[Path(__file__),*sorted((ROOT/'rl/banana_finetune').glob('*.py'))]
    hashes={str(p.resolve()):sha(p) for p in source_paths if p.is_file()}
    write(output/'source-sha256.json',hashes)
    for p in set(source_paths):
        if p.suffix in ('.py','.xml','.json') and p.is_file():
            rel=p.relative_to(ROOT.parent) if p.is_relative_to(ROOT.parent) else Path('installed')/p.relative_to('/')
            dest=output/'source-snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    protocol={'version':'direct-finetune-input-v2','noise_protocol':args.noise_protocol,'seeds':seeds,
              'language_protocol':args.language_protocol,
              'base_checkpoint_sha256':sha(CHECKPOINT/'model.safetensors'),'weights':str(args.weights.resolve()) if args.weights else None,
              'gamma_transition':.99,'decision_transitions':10,'episode_transitions':600,
              'chunk_shape':[50,32],'raw_shape':[50,7],'actor_privileged':False,'critic':'none',
              'physical_J_limits':[.5,.5,.5],'task':'lift-hold','scene_randomized':False}
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(5120*1024**2/torch.cuda.get_device_properties(0).total_memory)
    network=OriginalSmolVLAPolicy(CHECKPOINT,ASSETS)
    protocol['language']=configure_language(network,args.language_protocol)
    if args.weights:protocol['overlay']=load_overlay(network,args.weights)
    write(output/'protocol.json',protocol)
    physics=output/'physics';physics.mkdir()
    local,remote=Pipe();connection=DeadlineConnection(local)
    log=(output/'physics.log').open('w')
    child=subprocess.Popen([str(ROOT/'.venv-mujoco313/bin/python'),'-u',str(ROOT/'scripts/rl_baseline.py'),
                            '--child-fd',str(remote.fileno()),'--output',str(physics)],pass_fds=(remote.fileno(),),
                           start_new_session=True,env={**os.environ,'MUJOCO_GL':'egl','SMOLVLA_PARENT_PID':str(os.getpid()),
                            'SMOLVLA_GELLO_ROOT':str(ROOT.parent/'gello_teleop'),'SMOLVLA_SOFTBODY_VOLUME_MEASURE':'trilinear',
                            'SMOLVLA_GRAVITY_COMPENSATION':'arm_bias','SMOLVLA_WRIST_CAMERA_CONVENTION':'legacy',
                            'SMOLVLA_CONTACT_GUARD_PROTOCOL':'trilinear_v1','SMOLVLA_SOFTBODY_FAILURE_DIR':str(output/'physics_failures')},
                           stdout=log,stderr=subprocess.STDOUT)
    remote.close();rid=0;results=[]
    def checked(reply):
        if not reply['ok']:
            error=RemotePhysicsError if reply.get('worker_kind')=='physics' else RemoteWorkerError
            raise error(reply['error'])
        return reply
    def request(command,timeout=90,**kwargs):
        nonlocal rid
        rid+=1;reply=checked(connection.request({'command':command,'request_id':rid,**kwargs},timeout=timeout))
        if reply['request_id']!=rid:raise RuntimeError('IPC identity mismatch')
        return reply
    try:
        hello=checked(connection.recv(timeout=90))
        if hello['pid']!=child.pid or list(hello['model_volume_limits'])!=[.5,.5,.5]:raise RuntimeError('Physics identity/limits mismatch')
        for k,v in [('volume_measure','trilinear'),('gravity_compensation','arm_bias'),('wrist_camera_convention','legacy')]:
            if hello['physics_config'][k]!=v:raise RuntimeError('Frozen physics protocol changed: '+k)
        if hello['contact_guard_protocol']!='trilinear_v1':raise RuntimeError('Contact protection changed')
        write(output/'physics-manifest.json',hello)
        first_reset=None
        for episode,seed in enumerate(seeds):
            started=time.monotonic();case=output/f'seed-{seed}';case.mkdir()
            task=LiftTask();limiter=ResidualLimiter(SCALE*.2);previous=previous_ns=None
            rng=np.random.default_rng(seed);noise=rng.standard_normal((1,50,32),dtype=np.float32)
            minj=np.ones(3);peak=-1.;guardticks=0;infer_times=[];actionhash=hashlib.sha256();decisions=[]
            row={'seed':seed,'episode':episode}
            try:
                reset=request('reset',episode=episode,contact_guard=True,model_validity_limits=True)
                state=np.asarray(reset['state']);metrics=reset['metrics']
                if first_reset is None:first_reset=state.copy()
                elif not np.array_equal(state,first_reset):raise RuntimeError('Reset changed')
                np.save(case/'reset-state.npy',state,allow_pickle=False)
                request('observe')
                for k in range(600):
                    if k%10==0:
                        observation=request('observe');now=k*50_000_000
                        leftover=rtc_leftover(previous,previous_ns,now)
                        if k and args.noise_protocol=='iid-decision-v1':noise=rng.standard_normal((1,50,32),dtype=np.float32)
                        start=time.monotonic()
                        previous,chunk=network.compute_action_chunk_full(observation['wrist'],observation['external'],observation['state'],
                                          noise=noise,prev_chunk_left_over=leftover,inference_delay=0)
                        torch.cuda.synchronize();infer_times.append(time.monotonic()-start)
                        previous_ns=observed_ns=now;tag=f't{k:04d}'
                        np.savez_compressed(case/(tag+'.npz'),state=observation['state'],noise=noise,normalized=previous,chunk=chunk,
                                             leftover=np.zeros((0,32),np.float32) if leftover is None else leftover)
                        Image.fromarray(observation['wrist']).save(case/(tag+'-wrist.png'))
                        Image.fromarray(observation['external']).save(case/(tag+'-external.png'))
                        decisions.append({'tag':tag,'reward':0.,'duration':0})
                    base=schedule_actions(chunk,observed_ns,k*50_000_000);actions,_=limiter.apply(base,np.zeros(7,np.float32))
                    actionhash.update(actions.tobytes());result=request('step',episode=episode,transition=k,actions=actions,include_rows=True)
                    old_potential=task.potential(metrics);new_success=False;new_drop=False
                    for physical in result['rows']:
                        event=task.advance(physical);new_success|=event['new_success'];new_drop|=event['new_drop']
                        minj=np.minimum(minj,physical['flex_min_volume_ratios']);peak=max(peak,physical['banana_bottom_clearance_m'])
                        guardticks+=int(physical.get('contact_guard',{}).get('intervened',False))
                    metrics=result['metrics'];limit=result.get('model_limit')
                    if limit:task.success=False
                    reward=transition_reward(old_potential,task.potential(metrics),success=new_success,drop=new_drop,model_limit=bool(limit))
                    decision=decisions[-1];decision['reward']+=.99**decision['duration']*reward;decision['duration']+=1
                    if limit or task.success or task.dropped or k==599:
                        row.update(outcome='model_limit' if limit else 'success' if task.success else 'drop' if task.dropped else 'timeout',
                                   model_limit=limit,transitions=k+1,sim_seconds=metrics['sim_time']-reset['metrics']['sim_time']);break
                    if k%100==0:print('PROGRESS',seed,k,peak,flush=True)
                returns=mc_returns([d['reward'] for d in decisions],[d['duration'] for d in decisions])
                for d,r in zip(decisions,returns):d['return']=float(r)
                write(case/'decisions.json',decisions)
                row.update(min_J=minj.tolist(),peak_clearance_m=peak,contact_guard_ticks=guardticks,
                           action_sha256=actionhash.hexdigest(),inferences=len(decisions),inference_seconds_mean=float(np.mean(infer_times)))
            except RemotePhysicsError:row.update(outcome='physics_error',error=traceback.format_exc())
            finally:
                for p in physics.glob(f'episode_{episode:02d}_physics.jsonl*'):shutil.copyfile(p,case/p.name)
            row['wall_s']=time.monotonic()-started;results.append(row);write(case/'result.json',row)
            write(output/'progress.json',{'completed':len(results),'total':len(seeds),'episodes':results})
            print('CASE',json.dumps(row),flush=True)
            if row['outcome']=='physics_error':raise RuntimeError('Real physics failure; stop')
        unchanged=all(sha(p)==h for p,h in hashes.items())
        if not unchanged:raise RuntimeError('Sources changed during rollout')
        summary={o:sum(r['outcome']==o for r in results) for o in ['success','drop','timeout','model_limit','physics_error']}
        report={'status':'complete','summary':summary,'episodes':results,'sources_unchanged':True,'worker_pid':os.getpid()}
        if args.repeat_reference:
            prior=json.loads((args.repeat_reference/'result.json').read_text())['episodes']
            lookup={r['seed']:r for r in prior};pairs=[]
            for row in results:
                ref=lookup[row['seed']]
                pairs.append({'seed':row['seed'],'outcome_equal':row['outcome']==ref['outcome'],
                              'actions_bitwise_equal':row['action_sha256']==ref['action_sha256']})
            report['repeat']={'pairs':pairs,'passed':all(p['outcome_equal'] and p['actions_bitwise_equal'] for p in pairs)}
        write(output/'result.json',report)
        if args.repeat_reference and not report['repeat']['passed']:raise RuntimeError('Same-backend repeat did not match')
    except BaseException:
        (output/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        if child.poll() is None:
            try:request('close',timeout=3);child.wait(timeout=5)
            except Exception:pass
        cleanup_process_group(child,timeout=2);connection.close();log.close()
        try:os.killpg(child.pid,0);gone=False
        except ProcessLookupError:gone=True
        write(output/'process-cleanup.json',{'owned_pid':child.pid,'returncode':child.returncode,'owned_process_group_gone':gone})
        del network;gc.collect();torch.cuda.empty_cache()
        if not gone:raise RuntimeError('Physics group survived cleanup')

if __name__=='__main__':main()
