"""Short FP32 AdamW probe and cached-old-CFM FPO+BC network fine-tuning."""
from __future__ import annotations
import argparse
from collections import OrderedDict
import gc
import json
import os
from pathlib import Path
import shutil
import signal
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
from banana_finetune.training import demo_cfm,online_cfm,sha,configure_language,LANGUAGE_PROTOCOLS
from banana_finetune.objectives import fpo_loss,loo_advantages,bc_accumulation_weights
from banana_finetune.sampling import Draws
from verify_direct_checkpoint import CHECKPOINT,ASSETS,write,verification_identity,offline_evidence_gate
from checkpoint_resources import POWER

def parameter_hash(network,trainable):
    digest=hashlib.sha256()
    for k,p in network.policy.named_parameters():
        if p.requires_grad==trainable:
            digest.update(k.encode());digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

class RecordReader:
    def __init__(self):self.cache=OrderedDict()
    def get(self,path):
        key=str(path)
        if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
        with np.load(path,allow_pickle=False) as z:row={k:z[k].copy() for k in ['state','normalized','leftover']}
        row['wrist']=np.asarray(Image.open(path.with_name(path.stem+'-wrist.png')))
        row['external']=np.asarray(Image.open(path.with_name(path.stem+'-external.png')))
        self.cache[key]=row
        while len(self.cache)>16:self.cache.popitem(last=False)
        return row

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['bc','fpo'],required=True)
    parser.add_argument('--rollouts',type=Path)
    parser.add_argument('--updates',type=int,default=100)
    parser.add_argument('--accumulate',type=int,default=4)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--language-protocol',choices=LANGUAGE_PROTOCOLS,default='training-newline-v1')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if not 1<=args.updates<=300 or not 1<=args.accumulate<=4:raise ValueError('Short-regression budget exceeded')
    if args.mode=='fpo' and args.rollouts is None:raise ValueError('FPO needs completed original-policy rollouts')
    if POWER.read_text().strip()!='on':raise RuntimeError('GPU power/control must be on')
    def interrupted(signum,frame):raise KeyboardInterrupt('Owned learner interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    args.output.mkdir(parents=True);output=args.output.resolve()
    torch.set_num_threads(1);torch.manual_seed(args.seed);np.random.seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(5120*1024**2/torch.cuda.get_device_properties(0).total_memory)
    identity=verification_identity()
    offline=ROOT/'docs/reinforcement-learning/evidence/20261006-checkpoint-validation/offline-final'
    if not offline_evidence_gate(json.loads((offline/'alignment.json').read_text()),json.loads((offline/'gradient-check.json').read_text()),identity):
        raise RuntimeError('Original offline evidence changed')
    sources=list(map(Path,identity['sources_sha256']))+[Path(__file__),*sorted((ROOT/'rl/banana_finetune').glob('*.py'))]
    source_hashes={str(p.resolve()):sha(p) for p in sources if p.is_file()}
    write(output/'source-sha256.json',source_hashes)
    for p in sources:
        if p.suffix in ('.py','.json') and p.is_file():
            relative=p.relative_to(ROOT.parent) if p.is_relative_to(ROOT.parent) else Path('installed')/p.relative_to('/')
            dest=output/'source-snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    config={'version':'direct-finetune-input-v2','mode':args.mode,'updates':args.updates,'microbatch':1,'gradient_accumulation':args.accumulate,
            'language_protocol':args.language_protocol,'bc_reduction':'valid-timestep-v1',
            'optimizer':'AdamW','lr':1e-6,'betas':[.9,.95],'weight_decay':1e-10,'foreach':False,'grad_clip':1.,
            'precision':'float32','torch_allocator_mib':5120,'external_sampled_mib':6144,'frozen_vlm':True,
            'lambda_bc':1.,'fpo_clip':.2,'cfm_mc_samples':1,
            'bc_cfm_time':'0.001 + 0.999 * Beta(1.5,1.0)','online_cfm_time':'uniform(0,1)',
            'probe_cfm_time':.5,'cfm_reduction':'mean(full 50x32)',
            'advantage':'MC returns, other-episode same-index LOO baseline, std scaling','critic':'none',
            'actor_privileged':False,'base_checkpoint_sha256':sha(CHECKPOINT/'model.safetensors'),
            'seed':args.seed,'rollouts':str(args.rollouts.resolve()) if args.rollouts else None}
    write(output/'config.json',config)
    network=OriginalSmolVLAPolicy(CHECKPOINT,ASSETS)
    write(output/'language.json',configure_language(network,args.language_protocol))
    write(output/'load.json',network.load_report)
    before_frozen=parameter_hash(network,False);before_trainable=parameter_hash(network,True)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset_root=ROOT/'datasets/pick_banana_50ep_lerobot_v3_20261006'
    demo=LeRobotDataset('local/pick_banana',root=dataset_root,video_backend='pyav',return_uint8=True,
                        delta_timestamps={'action':[i/50 for i in range(50)]})
    demo_hashes={str(p.resolve()):sha(p) for p in dataset_root.rglob('*') if p.is_file()}
    write(output/'demo-source-sha256.json',demo_hashes)
    parameters=[p for p in network.policy.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=1e-6,betas=(.9,.95),weight_decay=1e-10,foreach=False)
    draws=Draws(args.seed);reader=RecordReader();buffer=[];rollout_hashes={}
    start_all=time.monotonic()
    def memory():
        return {'allocated_mib':torch.cuda.memory_allocated()/1024**2,'reserved_mib':torch.cuda.memory_reserved()/1024**2,
                'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,
                'gradient_mib':sum(p.grad.numel()*p.grad.element_size() for p in parameters if p.grad is not None)/1024**2,
                'optimizer_mib':sum(v.numel()*v.element_size() for s in optimizer.state.values() for v in s.values() if isinstance(v,torch.Tensor))/1024**2}
    try:
        if args.mode=='fpo':
            report=json.loads((args.rollouts/'result.json').read_text());protocol=json.loads((args.rollouts/'protocol.json').read_text())
            if report['status']!='complete' or protocol['weights'] is not None or protocol['seeds']!=list(range(301,317)):
                raise ValueError('Need exactly original on-policy training seeds301–316')
            if protocol['noise_protocol']!='iid-decision-v1' or protocol['base_checkpoint_sha256']!=config['base_checkpoint_sha256']:
                raise ValueError('On-policy sampler/checkpoint mismatch')
            if protocol.get('language_protocol','deployment-v1')!=args.language_protocol:
                raise ValueError('On-policy language protocol mismatch; collect again with matching language')
            all_decisions=[json.loads((args.rollouts/f"seed-{row['seed']}"/'decisions.json').read_text()) for row in report['episodes']]
            adv=loo_advantages([[d['return'] for d in row] for row in all_decisions])
            for row,decisions,advantages in zip(report['episodes'],all_decisions,adv):
                case=args.rollouts/f"seed-{row['seed']}"
                for d,a in zip(decisions,advantages):buffer.append({'path':case/(d['tag']+'.npz'),'advantage':float(a)})
            for p in args.rollouts.glob('seed-*/*'):
                if p.is_file():rollout_hashes[str(p.resolve())]=sha(p)
            for rel in ['protocol.json','result.json','physics-manifest.json','source-sha256.json','process-cleanup.json']:
                p=args.rollouts/rel;rollout_hashes[str(p.resolve())]=sha(p)
            write(output/'rollout-source-sha256.json',rollout_hashes)
            for i,item in enumerate(buffer):
                gen=np.random.default_rng(10_000_000+args.seed*10_000+i)
                item['mc_noise']=gen.standard_normal((1,50,32),dtype=np.float32);item['mc_time']=np.array([gen.uniform()],np.float32)
                with torch.no_grad():old=online_cfm(network,reader.get(item['path']),network.tensor(item['mc_noise']),network.tensor(item['mc_time']))
                item['old']=float(old.item())
                if i%50==0:print('OLD_CFM',i,len(buffer),item['old'],flush=True)
            np.savez_compressed(output/'old-cfm.npz',noise=np.concatenate([b['mc_noise'] for b in buffer]),
                                time=np.concatenate([b['mc_time'] for b in buffer]),old=[b['old'] for b in buffer],
                                advantage=[b['advantage'] for b in buffer],paths=[str(b['path']) for b in buffer])
            if not any(b['advantage']>0 for b in buffer) or not any(b['advantage']<0 for b in buffer):
                raise ValueError('RL has no positive/negative advantage contrast')
            # Verify actor-only gradients before the first BC term/optimizer step.
            item=next(b for b in buffer if b['advantage']>0)
            network.policy.zero_grad(set_to_none=True)
            current=online_cfm(network,reader.get(item['path']),network.tensor(item['mc_noise']),network.tensor(item['mc_time']))
            actor,diag=fpo_loss(current,network.tensor([item['old']]),network.tensor([item['advantage']]))
            actor.backward();groups={}
            for name,prefix in [('expert','model.vlm_with_expert.lm_expert.'),('state','model.state_proj.'),
                                ('action_out','model.action_out_proj.'),('frozen_vlm','model.vlm_with_expert.vlm.')]:
                params=[p for k,p in network.policy.named_parameters() if k.startswith(prefix)]
                grads=[p.grad for p in params if p.grad is not None]
                norm=float(torch.sqrt(sum((g.detach().square().sum() for g in grads),torch.zeros((),device=network.device))).item())
                groups[name]={'parameters':sum(p.numel() for p in params),'tensors_with_grad':len(grads),'grad_norm':norm,
                              'finite':all(bool(torch.isfinite(g).all()) for g in grads)}
                if (name=='frozen_vlm' and grads) or (name!='frozen_vlm' and (not grads or norm<=0 or not groups[name]['finite'])):
                    raise RuntimeError('Actor-only gradient check failed: '+name)
            write(output/'actor-gradient-check.json',{'optimizer_steps':0,'groups':groups,'initial_ratio':float(diag['ratio'].item())})
            network.policy.zero_grad(set_to_none=True);del current,actor,diag,grads,params
        # Same fixed training-population probe before/after, never called a held-out score.
        probe_indices=[100,8000,16000,24000,32000,40000,48000,56000]
        probes=[demo[i] for i in probe_indices]
        def probe():
            values=[]
            for i,sample in enumerate(probes):
                gen=np.random.default_rng(500000+i)
                with torch.no_grad():values.append(float(demo_cfm(network,sample,network.tensor(gen.standard_normal((1,50,32),dtype=np.float32)),network.tensor([.5])).item()))
            return values
        pre_probe=probe();write(output/'probe-before.json',{'indices':probe_indices,'cfm':pre_probe,'independent_holdout':False})
        ref=probes[0];wrist=ref['observation.images.wrist_rgb'].numpy().transpose(1,2,0);external=ref['observation.images.external_rgb'].numpy().transpose(1,2,0)
        sample_noise=np.random.default_rng(9876).standard_normal((1,50,32),dtype=np.float32)
        _,before_action=network.compute_action_chunk_full(wrist,external,ref['observation.state'].numpy(),noise=sample_noise)
        torch.cuda.reset_peak_memory_stats();rows=[]
        for step in range(1,args.updates+1):
            started=time.monotonic();optimizer.zero_grad(set_to_none=True);bc_values=[];actor_values=[];ratios=[];clips=[]
            sample_ids=[draws.demo(len(demo)) for _ in range(args.accumulate)]
            samples=[demo[index] for index in sample_ids]
            padding=torch.stack([s['action_is_pad'] for s in samples])
            bc_weights=bc_accumulation_weights(padding).tolist()
            for micro in range(args.accumulate):
                if args.mode=='fpo':
                    item=buffer[draws.online(len(buffer))]
                    current=online_cfm(network,reader.get(item['path']),network.tensor(item['mc_noise']),network.tensor(item['mc_time']))
                    actor,diag=fpo_loss(current,network.tensor([item['old']]),network.tensor([item['advantage']]))
                    if step==1 and abs(float(diag['ratio'].item())-1)>2e-5:raise RuntimeError('Initial old/current CFM ratio must be one')
                    (actor/args.accumulate).backward();actor_values.append(float(actor.detach().item()))
                    ratios.append(float(diag['ratio'].item()));clips.append(float(diag['clip_fraction'].item()))
                    del actor,current,diag
                bc=demo_cfm(network,samples[micro]);(bc*bc_weights[micro]).backward();bc_values.append(float(bc.detach().item()));del bc
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):raise RuntimeError('Nonfinite gradient')
            if any(p.grad is not None for p in network.model.vlm_with_expert.vlm.parameters()):raise RuntimeError('Frozen VLM received gradient')
            grad=float(torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True).item())
            optimizer.step();torch.cuda.synchronize()
            row={'update':step,'bc_loss':float(np.dot(bc_values,bc_weights)),'bc_sample_mean':float(np.mean(bc_values)),
                 'bc_valid_steps':(~padding).sum(dim=1).tolist(),'bc_weights':bc_weights,
                 'actor_loss':float(np.mean(actor_values)) if actor_values else 0.,
                 'ratio_mean':float(np.mean(ratios)) if ratios else 1.,'ratio_min':min(ratios) if ratios else 1.,'ratio_max':max(ratios) if ratios else 1.,
                 'clip_fraction':float(np.mean(clips)) if clips else 0.,'grad_norm_before_clip':grad,'demo_indices':sample_ids,
                 'wall_s':time.monotonic()-started,**memory()}
            rows.append(row)
            with (output/'updates.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
            write(output/'progress.json',{'completed_updates':step,'total_updates':args.updates,'last':row})
            if step==1 or step%10==0:print('UPDATE',json.dumps(row),flush=True)
        optimizer.zero_grad(set_to_none=True)
        post_probe=probe();_,after_action=network.compute_action_chunk_full(wrist,external,ref['observation.state'].numpy(),noise=sample_noise)
        np.savez_compressed(output/'action-probe.npz',before=before_action,after=after_action)
        after_frozen=parameter_hash(network,False);after_trainable=parameter_hash(network,True)
        if after_frozen!=before_frozen or after_trainable==before_trainable:raise RuntimeError('Frozen/trainable weight identity gate failed')
        if any(not torch.isfinite(p).all() for p in parameters):raise RuntimeError('Nonfinite trained weights')
        from safetensors.torch import save_file
        save_file({k:p.detach().cpu().contiguous() for k,p in network.policy.named_parameters() if p.requires_grad},str(output/'trainable.safetensors'))
        write(output/'weights.json',{'base_checkpoint_sha256':config['base_checkpoint_sha256'],'trainable_sha256':sha(output/'trainable.safetensors'),
                                    'language_protocol':args.language_protocol,'bc_reduction':config['bc_reduction'],
                                    'trainable_parameters':sum(p.numel() for p in parameters),'updates':args.updates,'mode':args.mode})
        torch.save({'optimizer':optimizer.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                    'numpy_rng':draws.state(),'completed_updates':args.updates,'config':config},output/'optimizer.pt')
        unchanged=all(sha(p)==h for p,h in {**source_hashes,**demo_hashes,**rollout_hashes}.items())
        report={'status':'complete' if unchanged else 'failed','completed_updates':args.updates,'frozen_unchanged':before_frozen==after_frozen,
                'trainable_changed':before_trainable!=after_trainable,'before_frozen_sha256':before_frozen,'after_frozen_sha256':after_frozen,
                'before_trainable_sha256':before_trainable,'after_trainable_sha256':after_trainable,
                'input_sources_unchanged':unchanged,'probe_before':pre_probe,'probe_after':post_probe,'probe_independent_holdout':False,
                'max_raw_action_probe_change':float(np.abs(after_action-before_action).max()),'wall_s':time.monotonic()-start_all,
                'trainable_parameters':sum(p.numel() for p in parameters),'on_policy_decisions':len(buffer),**memory()}
        write(output/'result.json',report);print('RESULT',json.dumps(report),flush=True)
        if not unchanged:raise RuntimeError('Training inputs changed')
    except BaseException:
        (output/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        del optimizer,network;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
