#!/usr/bin/env python3
"""One continuous simulation PPO run, then serial paired milestone evaluation."""
import argparse,csv,hashlib,json,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'rl'),str(ROOT/'scripts')]
from banana_residual.learning_curve import prepare_milestone
from banana_residual.checkpoint import read_bundle
from train_residual_ppo import prepare_training_config
FROZEN=ROOT/'docs/reinforcement-learning/evidence/20261002-contact-guard-adaptation/frozen-protocol.json'
MILESTONES=(8192,16384,32768,65536,81920)

def install_stop_handlers():
    def interrupted(signum,frame):raise KeyboardInterrupt('owned training job interrupted')
    for signum in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(signum,interrupted)

def run_command(command, logfile):
    """Signal only this explicitly owned child; its trainer cleans up its worker."""
    with Path(logfile).open('x') as log:
        child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            returncode=child.wait()
            if returncode:raise subprocess.CalledProcessError(returncode,command)
        except BaseException:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
            raise

def evaluation_training_directory(path, config):
    path=Path(path).resolve()
    if json.loads((path/'config.json').read_text())!=config:raise ValueError('evaluation-only training config mismatch')
    record=read_bundle(path)
    if record['num_timesteps']!=config['total_timesteps']:raise ValueError('evaluation-only checkpoint has not reached total budget')
    return path

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def atomic_json(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False));temporary.replace(path)

def check_gpu():
    gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
    if gpu:raise RuntimeError('GPU compute process present; leave it untouched: '+gpu)
    return dict(unix=time.time(),compute_processes=gpu)

def validate(config):
    frozen=json.loads(FROZEN.read_text());cfg=json.loads(config.read_text());prepare_training_config(cfg)
    if digest(config)!=frozen['config_sha256']:raise ValueError('config does not match frozen 81920-step experiment')
    for name,h in frozen['source_sha256'].items():
        if name in ('scripts/train_residual_ppo.py','rl/banana_residual/checkpoint.py'):continue
        if digest(ROOT/name)!=h:raise ValueError('frozen environment/control/evaluation source changed: '+name)
    for name,h in frozen['base_model_hashes'].items():
        if digest(Path(frozen['base_model'])/name)!=h:raise ValueError('frozen base model changed: '+name)
    if cfg['total_timesteps']!=MILESTONES[-1] or any(step%cfg['n_steps'] for step in MILESTONES):raise ValueError('milestones must align to rollout updates')
    if any(2001<=s<=2050 for s in cfg['base_seed_pool']+cfg['validation_base_seeds']):raise ValueError('sealed holdout used')
    free=shutil.disk_usage(ROOT).free
    if free<8*1024**3:raise RuntimeError('at least 8 GiB free disk required')
    return cfg,frozen,free

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'rl/configs/residual_ppo_81920_trilinear_arm_bias_guard_v1.json')
    parser.add_argument('--resume-from',type=Path,help='Previous training directory; resumes into a new run')
    parser.add_argument('--evaluate-from',type=Path,help='Completed training checkpoint directory; only package/evaluate in a new output directory')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if args.resume_from and args.evaluate_from:parser.error('resume-from and evaluate-from are mutually exclusive')
    install_stop_handlers()
    cfg,frozen,free=validate(args.config);gpu=check_gpu()
    evaluation_source=evaluation_training_directory(args.evaluate_from,cfg) if args.evaluate_from else None
    if args.check_only:
        print(json.dumps(dict(status='ready',protocol=frozen['id'],steps=cfg['total_timesteps'],milestones=MILESTONES,free_bytes=free,gpu=gpu)));return
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(args.config,out/'config.json')
    sources=[Path(__file__),ROOT/'scripts/train_residual_ppo.py',ROOT/'scripts/evaluate_pad_protocol.py',*sorted((ROOT/'rl/banana_residual').glob('*.py'))]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in sources}
    for p in sources:
        target=out/'source-snapshot'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    atomic_json(out/'plan.json',dict(protocol=frozen['id'],frozen_protocol=str(FROZEN),frozen_protocol_sha256=digest(FROZEN),config_sha256=digest(args.config),milestones=MILESTONES,evaluation_schedule='after continuous training completes',training_seed=cfg['seed'],training_base_seeds=cfg['base_seed_pool'],evaluation_base_seeds=cfg['validation_base_seeds'],holdout_used=False,source_sha256=hashes,resume_from=str(args.resume_from.resolve()) if args.resume_from else None,evaluate_from=str(evaluation_source) if evaluation_source else None))
    began=time.monotonic();state=dict(status='running',phase='training_preflight',pid=os.getpid(),started_unix=time.time(),target_timesteps=cfg['total_timesteps'])
    def status(**values):
        state.update(values,wall_s=time.monotonic()-began);atomic_json(out/'status.json',state)
    def run(name,command):
        atomic_json(out/f'gpu-precheck-{name}.json',check_gpu())
        atomic_json(out/f'command-{name}.json',command);print('START '+name,flush=True)
        run_command(command,out/f'{name}.log')
        print('DONE '+name,flush=True)
    status()
    try:
        training=evaluation_source or out/'training'
        if evaluation_source is None:
            command=[sys.executable,'-u',str(ROOT/'scripts/train_residual_ppo.py'),'--config',str(out/'config.json'),'--output',str(training),'--keep-all-checkpoints']
            if args.resume_from:command+=['--resume-from',str(args.resume_from.resolve())]
            run('training',command)
            result=json.loads((training/'result.json').read_text())
            if result['status']!='completed' or result['actual_timesteps']!=cfg['total_timesteps']:raise RuntimeError('training incomplete')
        status(phase='packaging_milestones',actual_timesteps=cfg['total_timesteps'])
        methods=['zero','fixed_grip'];mapping={}
        for step in MILESTONES:
            directory=out/'milestones'/f'step-{step:08d}'
            prepare_milestone(training,step,directory)
            name='ppo:'+str(directory);methods.append(name);mapping[name]=step
        # Refuse to evaluate a different environment/source revision after a long run.
        validate(out/'config.json')
        for name,h in hashes.items():
            if digest(ROOT/name)!=h:raise ValueError('source changed during training: '+name)
        status(phase='paired_milestone_evaluation')
        command=[sys.executable,'-u',str(ROOT/'scripts/evaluate_pad_protocol.py'),'--output',str(out/'evaluation'),
            '--config',str(out/'config.json'),'--volume-measure',cfg['volume_measure'],'--gravity-compensation',cfg['gravity_compensation'],
            '--wrist-camera-convention',cfg['wrist_camera_convention'],'--contact-guard-protocol',cfg['contact_guard_protocol'],
            '--arm-residual-multiplier',str(cfg['arm_residual_multiplier']),'--retain-trajectories','--methods',*methods,'--seeds',*map(str,cfg['validation_base_seeds'])]
        run('evaluation',command)
        summary=json.loads((out/'evaluation/summary.json').read_text())
        if summary['status']!='completed':raise RuntimeError('milestone evaluation incomplete')
        episodes=[json.loads(s) for s in (out/'evaluation/episodes.jsonl').read_text().splitlines()]
        base={r['base_seed']:r['outcome']=='success' for r in episodes if r['method']=='zero'}
        curve=[]
        for name in methods:
            rows=[r for r in episodes if r['method']==name];metrics=summary['summary'][name]
            curve.append(dict(method='ppo' if name in mapping else name,training_steps=mapping.get(name,0),**metrics,
                rescued_vs_zero=sum(r['outcome']=='success' and not base[r['base_seed']] for r in rows),
                lost_vs_zero=sum(r['outcome']!='success' and base[r['base_seed']] for r in rows)))
        atomic_json(out/'learning-curve.json',dict(rows=curve,note='Repeated diagnostic noise seeds in one fixed scene; no formal significance or heldout claim'))
        with (out/'learning-curve.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(curve[0]));writer.writeheader();writer.writerows(curve)
        errors=sum(row['physics_error'] for row in curve)
        status(status='completed_with_physics_errors' if errors else 'completed',phase='finished',learning_curve='learning-curve.json',gpu=check_gpu())
    except BaseException:
        status(status='failed',error=traceback.format_exc());raise

if __name__=='__main__':main()
