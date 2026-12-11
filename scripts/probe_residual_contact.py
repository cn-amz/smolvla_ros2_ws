"""Closed-loop contact-governor validation; simulation only, no PPO updates."""
import argparse,json,sys,time,traceback,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'rl'),str(ROOT/'scripts')]
from banana_residual.env import BananaResidualEnv
from rl_probe.resources import ResourceMonitor

def run(args):
 out=args.output.resolve();out.mkdir(exist_ok=False,parents=True)
 monitor=ResourceMonitor(out);monitor.start();env=None;results=[]
 cases=[('zero_off',False,0),('zero_on',True,0),('fixed_original',True,0),('fixed_conservative',True,0),('random_42',True,42),('random_43',True,43),('random_44',True,44)]
 if args.cases:
  selected=set(args.cases.split(','))
  if selected-{c[0] for c in cases}:raise ValueError('unknown probe case')
  by_name={c[0]:c for c in cases};cases=[by_name[name] for name in args.cases.split(',')]
 (out/'sources.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'scripts/rl_baseline.py',*list((ROOT/'rl/banana_residual').glob('*.py'))]},indent=2))
 try:
  for name,guard,seed in cases:
   monitor.phase=name
   # Single model/physics process retained; governor and residual scale reset each episode.
   if env is None:env=BananaResidualEnv(out/'environment',contact_guard=guard,residual_gain=.2)
   env.contact_guard=guard;env.residual_gain=1. if name=='fixed_original' else .2
   env.reset();rejections_at_reset=env.metrics['rejected_substeps'];rng=np.random.default_rng(seed);start=time.perf_counter();interventions=0;success=False;peak=-1.;mins=np.ones(3)
   for k in range(600):
    u=np.zeros(7,np.float32)
    if name.startswith('fixed_'):u[6]=.5
    if name.startswith('random'):u=np.clip(rng.normal(0,.22313016,7),-1,1).astype(np.float32)
    _,reward,term,trunc,info=env.step(u)
    interventions+=info['contact_guard_ticks'];mins=np.minimum(mins,env.metrics['flex_min_volume_ratios']);peak=max(peak,env.metrics['banana_bottom_clearance_m']);success=info['is_success']
    if term or trunc:break
   row=dict(case=name,episode=env.episode,seed=seed,steps=k+1,wall_s=time.perf_counter()-start,success=success,terminated=term,truncated=trunc,intervention_ticks=interventions,minimum_volume_ratios_50ms=mins.tolist(),peak_clearance_m=peak,rejected_substeps=env.metrics['rejected_substeps']-rejections_at_reset)
   row['transitions_per_s']=row['steps']/row['wall_s']
   if name=='zero_off':
    ref=[json.loads(x) for x in (ROOT/'docs/rl-15000-resource-20260922-warmed/episode_00_physics.jsonl').read_text().splitlines()]
    actual=[json.loads(x) for x in (out/f'environment/physics/episode_{env.episode:02d}_physics.jsonl').read_text().splitlines()]
    if len(ref)!=len(actual):raise RuntimeError('baseline length mismatch')
    row['baseline_max_abs_diff']={key:float(np.max(abs(np.asarray([r[key] for r in ref])-np.asarray([r[key] for r in actual])))) for key in ['state','applied_ctrl','banana_center']}
    if max(row['baseline_max_abs_diff'].values())>1e-5:raise RuntimeError('baseline changed with governor off')
   results.append(row);(out/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(row),flush=True)
 except BaseException:
  (out/'failure.txt').write_text(traceback.format_exc());raise
 finally:
  if env:env.close()
  (out/'resource_summary.json').write_text(json.dumps(monitor.close(),indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',help='optional comma-separated case names');run(p.parse_args())
