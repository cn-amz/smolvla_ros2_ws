#!/usr/bin/env python3
"""Local, bounded supervision and evidence-based PPO seed replication. No API calls."""
import argparse,collections,contextlib,datetime,fcntl,hashlib,json,math,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'rl/configs/residual_ppo_81920_trilinear_arm_bias_guard_v1.json'
STEPS=(8192,16384,32768,65536,81920)
SEEDS=tuple(range(101,109))
OUTCOMES=('success','drop','timeout','model_limit','physics_error')
METHODS=('zero','fixed_grip',*(f'ppo:{s}' for s in STEPS))

def now():return datetime.datetime.now().astimezone().isoformat()
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def atomic(path,value):
 path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
 with temp.open('w') as f:
  json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 temp.replace(path)

def read_journal(path):
 path=Path(path)
 if not path.exists():return []
 raw=path.read_bytes();lines=raw.splitlines()
 if raw and not raw.endswith(b'\n'):lines=lines[:-1]
 return [json.loads(line) for line in lines]

@contextlib.contextmanager
def monitor_lock(path):
 with Path(path).open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:yield
  finally:fcntl.flock(lock,fcntl.LOCK_UN)

def process_identity(pid):
 if type(pid) is not int or pid<=1:raise ValueError('invalid PID')
 p=Path('/proc')/str(pid);stat=(p/'stat').read_text().rsplit(')',1)[1].split()
 return dict(pid=pid,start_ticks=stat[19],state=stat[0],command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode())

def same_process(identity):
 try:
  current=process_identity(identity['pid'])
  return current['start_ticks']==identity['start_ticks'] and current['state']!='Z'
 except (FileNotFoundError,ProcessLookupError):return False

def seed_variant(base,seed):
 if type(seed) is not int or seed not in (43,44):raise ValueError('only seed43/44 authorized')
 return dict(base,seed=seed)

def validate_variant(candidate,base):
 if candidate!=seed_variant(base,candidate.get('seed')):raise ValueError('replication may change only training seed')

def assess_rows(rows):
 groups={m:{} for m in METHODS}
 for row in rows:
  method,seed,outcome=row['method'],row['base_seed'],row['outcome']
  if method not in groups or type(seed) is not int or seed not in SEEDS or outcome not in OUTCOMES or seed in groups[method]:
   raise ValueError('unknown, duplicate or unpaired evaluation row')
  groups[method][seed]=outcome
 if any(set(group)!=set(SEEDS) for group in groups.values()):raise ValueError('incomplete paired evaluation')
 counts={m:{o:sum(v==o for v in group.values()) for o in OUTCOMES} for m,group in groups.items()}
 final=groups['ppo:81920'];zero=groups['zero'];fixed=groups['fixed_grip']
 def paired(base):
  return dict(rescued=[s for s in SEEDS if final[s]=='success' and base[s]!='success'],lost=[s for s in SEEDS if final[s]!='success' and base[s]=='success'])
 reasons=[];f=counts['ppo:81920']
 if any(c['physics_error'] for c in counts.values()):reasons.append('任一阶段存在 physics_error')
 if f['success']<=counts['zero']['success']:reasons.append('最终模型未优于 zero')
 if f['success']<counts['fixed_grip']['success']:reasons.append('最终模型低于 fixed_grip')
 if paired(zero)['lost']:reasons.append('最终模型丢失原模型已成功种子')
 if f['model_limit']>min(counts['zero']['model_limit'],counts['fixed_grip']['model_limit']):reasons.append('最终模型增加 model_limit')
 return dict(replicate=not reasons,reasons=reasons,counts=counts,final_vs_zero=paired(zero),final_vs_fixed=paired(fixed),safety_ok=not any(c['physics_error'] for c in counts.values()))

def resource_reasons(disk_bytes,ram_bytes,gpu_free_mib,compute_processes):
 reasons=[]
 if disk_bytes<12*1024**3:reasons.append('磁盘不足12GiB')
 if ram_bytes<4*1024**3:reasons.append('可用内存不足4GiB')
 if gpu_free_mib<3072:reasons.append('空闲显存不足3GiB')
 if compute_processes.strip():reasons.append('GPU仍有计算进程，不抢占')
 return reasons

def resources():
 def query(args):return subprocess.run(['nvidia-smi',*args,'--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
 procs=query(['--query-compute-apps=pid,process_name'])
 free=[int(v) for v in query(['--query-gpu=memory.free']).splitlines()]
 mem=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
 values=dict(disk_bytes=shutil.disk_usage(ROOT).free,ram_bytes=int(mem['MemAvailable'].split()[0])*1024,gpu_free_mib=min(free),compute_processes=procs)
 return dict(**values,reasons=resource_reasons(**values),observed_at=now())

def verify_sources(hashes):
 for rel,expected in hashes.items():
  if digest(ROOT/rel)!=expected:raise ValueError('source changed: '+rel)

def progress(run,started_unix=None):
 training=run/'training';result=read(training/'result.json') if (training/'result.json').exists() else {}
 episodes=read_journal(training/'training_episodes.jsonl')
 evaluation=read_journal(run/'evaluation/episodes.jsonl')
 paths=[training/'result.json',training/'updates.jsonl',training/'training_episodes.jsonl',run/'evaluation/episodes.jsonl',run/'status.json',run/'training.log',run/'evaluation.log']
 fallback=started_unix if started_unix is not None else run.stat().st_mtime
 latest=max((p.stat().st_mtime for p in paths if p.exists()),default=fallback)
 return dict(observed_at=now(),run=str(run),status=read(run/'status.json') if (run/'status.json').exists() else {},phase=(training/'phase.txt').read_text().strip() if (training/'phase.txt').exists() else 'starting',completed_update_steps=result.get('actual_timesteps',0),training_episodes=len(episodes),training_outcomes=dict(collections.Counter(e['outcome'] for e in episodes)),evaluation_episodes=len(evaluation),seconds_since_progress=time.time()-latest)

def analyze(run,out):
 status=read(run/'status.json')
 if status['status'] not in ('completed','completed_with_physics_errors'):raise ValueError('run not completed')
 plan=read(run/'plan.json');verify_sources(plan['source_sha256'])
 cfg=read(run/'config.json');base=read(CONFIG)
 if cfg.get('seed')==42:
  if cfg!=base:raise ValueError('seed42 configuration drift')
 else:validate_variant(cfg,base)
 result=read(run/'training/result.json')
 if result['status']!='completed' or result['actual_timesteps']!=81920:raise ValueError('training budget incomplete')
 summary=read(run/'evaluation/summary.json')
 if summary['status']!='completed' or not summary['normalization_frozen'] or not summary['checkpoints_unchanged']:raise ValueError('evaluation integrity failed')
 protocol=read(run/'evaluation/protocol.json')
 for key in ('volume_measure','gravity_compensation','wrist_camera_convention','contact_guard_protocol','arm_residual_multiplier','residual_gain','max_episode_steps'):
  if protocol[key]!=cfg[key]:raise ValueError('evaluation protocol drift: '+key)
 if protocol['seeds']!=list(SEEDS):raise ValueError('evaluation seed drift')
 mapping={'zero':'zero','fixed_grip':'fixed_grip',**{f"ppo:{run/'milestones'/f'step-{step:08d}'}":f'ppo:{step}' for step in STEPS}}
 if set(protocol['methods'])!=set(mapping):raise ValueError('evaluation checkpoint set drift')
 rows=read_journal(run/'evaluation/episodes.jsonl')
 normalized=[dict(row,method=mapping[row['method']]) for row in rows]
 assessment=assess_rows(normalized)
 for method,label in mapping.items():
  for outcome,count in assessment['counts'][label].items():
   if summary['summary'][method][outcome]!=count:raise ValueError('summary disagrees with raw episodes')
 curve=read(run/'learning-curve.json')
 if len(curve['rows'])!=7:raise ValueError('learning curve incomplete')
 for row in curve['rows']:
  label=f"ppo:{row['training_steps']}" if row['method']=='ppo' else row['method']
  for outcome,count in assessment['counts'][label].items():
   if row[outcome]!=count:raise ValueError('learning curve disagrees with raw episodes')
 updates=read_journal(run/'training/updates.jsonl')
 if [u['timesteps'] for u in updates]!=list(range(512,81921,512)):raise ValueError('missing training updates')
 if not all(math.isfinite(v) for u in updates for v in u['metrics'].values()):raise ValueError('nonfinite training metrics')
 training=read_journal(run/'training/training_episodes.jsonl')
 if any(e['outcome'] not in OUTCOMES for e in training):raise ValueError('unknown training outcome')
 if any(e['outcome']=='physics_error' for e in training):
  assessment['safety_ok']=False;assessment['replicate']=False;assessment['reasons'].append('训练回合存在 physics_error')
 windows=[]
 for lo,hi in [(0,8192),(8192,32768),(32768,65536),(65536,81920)]:
  episodes=[e for e in training if lo<e['training_step']<=hi]
  windows.append(dict(start=lo,end=hi,n=len(episodes),outcomes=dict(collections.Counter(e['outcome'] for e in episodes))))
 answer=dict(observed_at=now(),run=str(run),training_seed=cfg['seed'],**assessment,training_windows=windows,last_update_metrics=updates[-1]['metrics'],evidence_hashes={str(p.relative_to(run)):digest(p) for p in (run/'evaluation/episodes.jsonl',run/'evaluation/summary.json',run/'learning-curve.json',run/'training/result.json')})
 atomic(out/f"analysis-seed{cfg['seed']}.json",answer)
 lines=[f"# seed{cfg['seed']}：81,920 步训练自动分析",'',f"分析时间：{answer['observed_at']}",'', '| 方法 / 步数 | success | drop | timeout | model_limit | physics_error |','|---|---:|---:|---:|---:|---:|']
 for name,c in assessment['counts'].items():lines.append('| '+name+' | '+' | '.join(str(c[o]) for o in OUTCOMES)+' |')
 lines+=['',f"最终模型相对 zero：救回 {assessment['final_vs_zero']['rescued']}；丢失 {assessment['final_vs_zero']['lost']}。",f"最终模型相对 fixed_grip：救回 {assessment['final_vs_fixed']['rescued']}；丢失 {assessment['final_vs_fixed']['lost']}。",'', '续跑门槛：'+('达到' if assessment['replicate'] else '未达到：'+'；'.join(assessment['reasons'])),'','## 训练回合分布（不等于评测成功率）','']
 for w in windows:lines.append(f"- {w['start']}–{w['end']} 步：{w['n']} 回合，{w['outcomes']}")
 lines+=['','## 解释边界','','同一固定场景、8 个重复诊断噪声种子；每个回合对应 12.5 个百分点，不是独立场景泛化或显著性结论。门槛固定使用最终模型，不能改用最好的中途检查点。','', '原模型与固定残差共同失败的种子可能涉及视觉/基座能力或环境差异，单凭这组成功率不能确定因果。physics_error 单独视为数值故障，model_limit 是触及物理有效性边界；训练 loss 不能单独证明策略收敛。','', '基座模型冻结，PPO 使用特权状态；因此任何增益属于本协议下残差控制的增益。2001–2050 留出集未使用。']
 (out/f"analysis-seed{cfg['seed']}.md").write_text('\n'.join(lines)+'\n')
 return answer

def aggregate(out,analyses):
 rows=[dict(training_seed=a['training_seed'],**a['counts']['ppo:81920']) for a in analyses]
 rates=[r['success']/8 for r in rows]
 value=dict(observed_at=now(),final_models=rows,mean_success_rate=sum(rates)/len(rates),min_success_rate=min(rates),max_success_rate=max(rates),note='Same diagnostic noise seeds; report every completed training seed. No pooled independent-scene significance claim.')
 atomic(out/'aggregate.json',value)
 (out/'aggregate.md').write_text('# 多种子最终模型汇总\n\n'+'\n'.join(f"- seed{r['training_seed']}：{r['success']}/8 成功，model_limit={r['model_limit']}，physics_error={r['physics_error']}。" for r in rows)+f"\n\n平均成功率 {value['mean_success_rate']:.1%}；范围 {value['min_success_rate']:.1%}–{value['max_success_rate']:.1%}。同一组诊断种子，不视作独立场景。\n")

def supervise(out,initial,once=False):
 plan=read(out/'plan.json');verify_sources(plan['source_sha256'])
 statefile=out/'monitor-state.json'
 state=read(statefile) if statefile.exists() else dict(status='monitoring',started_unix=time.time(),runs=[dict(seed=42,path=str(initial),identity=plan['initial_identity'])],analyses=[])
 def save(**values):
  state.update(values,observed_at=now(),monitor_pid=os.getpid());atomic(statefile,state)
 while True:
  verify_sources(plan['source_sha256'])
  if (out/'monitor.stop').exists():save(status='stopped',reason='monitor.stop exists; running training left untouched');return
  if time.time()-state['started_unix']>36*3600:save(status='stopped',reason='36h monitor budget exhausted; running training left untouched');return
  runinfo=state['runs'][-1];run=Path(runinfo['path']);snapshot=progress(run,runinfo.get('launched_unix',state['started_unix']));atomic(out/'live.json',snapshot)
  if once:return
  runstatus=snapshot['status'].get('status')
  if runstatus in ('completed','completed_with_physics_errors'):
   if not any(a['training_seed']==runinfo['seed'] for a in state['analyses']):
    a=analyze(run,out);state['analyses'].append(a);aggregate(out,state['analyses']);save(status='analyzed')
   a=state['analyses'][-1]
   if not a['safety_ok']:save(status='stopped',reason='physics_error; no additional training');return
   if runinfo['seed']==42 and not a['replicate']:save(status='completed',reason='seed42 failed fixed replication gate; analysis saved');return
   if runinfo['seed']==44:save(status='completed',reason='two authorized replications finished; all results retained');return
   if same_process(runinfo['identity']):save(status='waiting_for_previous_process_exit');time.sleep(30);continue
   res=resources();atomic(out/'resources-latest.json',res)
   if res['reasons']:save(status='resource_blocked',reason='; '.join(res['reasons']));return
   seed=runinfo['seed']+1;target=out.parent/f'20261003-ppo-81920-seed{seed}'
   intent=out/f'launch-seed{seed}.json'
   if target.exists() or intent.exists():raise FileExistsError('refuse duplicate or ambiguous launch: '+str(target))
   cfg=out/f'config-seed{seed}.json';atomic(cfg,seed_variant(read(CONFIG),seed))
   command=[str(ROOT/'.venv-rl/bin/python'),'-u',str(ROOT/'scripts/run_residual_seed_replication.py'),'--output',str(target),'--config',str(cfg)]
   atomic(intent,dict(seed=seed,command=command,created_at=now(),resources=res,status='launch_intent'))
   env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
   with (out/f'seed{seed}-launcher.log').open('x') as log:
    child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
   identity=process_identity(child.pid)
   atomic(intent,dict(seed=seed,command=command,created_at=now(),identity=identity,status='launched'))
   state['runs'].append(dict(seed=seed,path=str(target),identity=identity,launched_unix=time.time()));save(status='monitoring')
  elif snapshot['training_outcomes'].get('physics_error',0):
   save(status='stopped',reason='training physics_error; no additional training');return
  elif runstatus in ('failed','interrupted'):
   save(status='stopped',reason='training/evaluation failed; see run status',run_failure=snapshot['status']);return
  elif not same_process(runinfo['identity']):
   save(status='stopped',reason='expected process exited or PID reused before completion');return
  elif snapshot['seconds_since_progress']>1200:
   save(status='stalled',reason='no recorded progress for20min; no kill or duplicate launch');return
  else:save(status='monitoring')
  time.sleep(30)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--initial',type=Path,required=True);parser.add_argument('--once',action='store_true');args=parser.parse_args()
 out=args.output.resolve()
 with monitor_lock(ROOT/'docs/reinforcement-learning/evidence/residual-training-monitor.lock'):
  try:supervise(out,args.initial.resolve(),args.once)
  except BaseException:
   atomic(out/'monitor-error.json',dict(observed_at=now(),error=traceback.format_exc()))
   state=read(out/'monitor-state.json') if (out/'monitor-state.json').exists() else {}
   atomic(out/'monitor-state.json',dict(state,status='failed',observed_at=now(),error='see monitor-error.json'));raise

if __name__=='__main__':main()
