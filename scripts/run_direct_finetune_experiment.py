"""Serial monitored continuation, automatic comparison; never launch a big run."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'rl'))
from banana_finetune.sampling import Draws

def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def completed(root,stage):
    result=read(root/stage/'result.json');guard=read(root/(stage+'-guard')/'result.json')
    if (result['status']!='complete' or guard['status']!='passed' or guard['error'] is not None or guard['returncode']!=0
        or not guard['owned_process_group_gone'] or not guard['owned_descendants_gone']
        or not guard['post_worker_exit_observation_complete'] or guard['post_worker_exit_observation_s']<60
        or guard['post_worker_exit_observation_errors']):raise RuntimeError('Stage/resource/cleanup gate failed: '+stage)
    if stage=='repeat' and not result['repeat']['passed']:raise RuntimeError('Repeat gate failed')
    if stage in ('bc','fpo') and (result['completed_updates']!=100 or not result['frozen_unchanged'] or not result['trainable_changed'] or not result['input_sources_unchanged']):
        raise RuntimeError('Optimizer/weight gate failed: '+stage)
    for path,sha in read(root/stage/'source-sha256.json').items():
        if digest(Path(path))==sha:continue
        if stage!='bc' or Path(path)!=ROOT/'scripts/direct_finetune_train.py':raise RuntimeError('Source changed since phase: '+path)
        # Adopt exactly the independently reviewed FPO-only trainer revision;
        # BC's executed source/result/weights remain historical and read-only.
        transition=read(root/'bc-source-adoption.json')
        snapshot=root/'bc/source-snapshot/smolvla_ros2_ws/scripts/direct_finetune_train.py'
        if (transition['old_source_sha256']!=sha or transition['new_source_sha256']!=digest(Path(path))
            or digest(snapshot)!=sha or transition['bc_result_sha256']!=digest(root/'bc/result.json')
            or transition['bc_trainable_sha256']!=digest(root/'bc/trainable.safetensors')
            or transition['source_diff_sha256']!=digest(root/'fpo-trainer-v2.diff')):
            raise RuntimeError('Historical BC source adoption mismatch')
        config=read(root/'bc/config.json');draws=Draws(config['seed'])
        frames=read(ROOT/'datasets/pick_banana_50ep_lerobot_v3_20261006/meta/info.json')['total_frames']
        updates=[json.loads(l) for l in (root/'bc/updates.jsonl').read_text().splitlines()]
        if len(updates)!=100 or any(r['update']!=i+1 or r['demo_indices']!=[draws.demo(frames) for _ in range(config['gradient_accumulation'])] for i,r in enumerate(updates)):
            raise RuntimeError('New demo RNG does not reproduce executed BC schedule')
    return {'result_sha256':digest(root/stage/'result.json'),'guard_sha256':digest(root/(stage+'-guard')/'result.json')}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    root=args.output.resolve()
    if (root/'pipeline.json').exists():raise FileExistsError('Pipeline status already exists; inspect before restarting')
    adopted={s:completed(root,s) for s in ['repeat','bc']}
    lib=Path('/home/kaly-guo/anaconda3/envs/smolvla_ur5e/lib/python3.12/site-packages')
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
         'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_CACHE':'/tmp/smolvla-checkpoint-cache',
         'LD_LIBRARY_PATH':':'.join(str(lib/p) for p in ['nvidia/cu13/lib','nvidia/cudnn/lib','tensorrt_libs']),
         'MPLCONFIGDIR':'/tmp/smolvla-mpl','XDG_CACHE_HOME':'/tmp/smolvla-cache'}
    python=str(ROOT/'.venv-dataset/bin/python');rollout=str(ROOT/'scripts/direct_finetune_rollout.py')
    train=str(ROOT/'scripts/direct_finetune_train.py');seeds=[str(s) for s in range(101,109)]
    stages=[('original',[python,'-u',rollout,'--output',str(root/'original'),'--seeds',*seeds]),
            ('collect',[python,'-u',rollout,'--output',str(root/'collect'),'--seeds',*[str(s) for s in range(301,317)]]),
            ('fpo',[python,'-u',train,'--output',str(root/'fpo'),'--mode','fpo','--rollouts',str(root/'collect'),'--updates','100','--accumulate','4','--seed','42']),
            ('bc-eval',[python,'-u',rollout,'--output',str(root/'bc-eval'),'--weights',str(root/'bc'),'--seeds',*seeds]),
            ('rl-eval',[python,'-u',rollout,'--output',str(root/'rl-eval'),'--weights',str(root/'fpo'),'--seeds',*seeds])]
    sources=[Path(__file__),ROOT/'scripts/analyze_direct_finetune.py',ROOT/'scripts/direct_finetune_rollout.py',
             ROOT/'scripts/direct_finetune_train.py',*sorted((ROOT/'rl/banana_finetune').glob('*.py'))]
    sourcehashes={str(p):digest(p) for p in sources};write(root/'pipeline-source-sha256.json',sourcehashes)
    status={'status':'running','started':datetime.now().astimezone().isoformat(),'pid':os.getpid(),'stages':[],
            'adopted':adopted,'current':None,'auto_large_training':False}
    worker=None
    def interrupted(signum,frame):raise KeyboardInterrupt('Owned experiment supervisor interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        write(root/'pipeline.json',status)
        for stage,argv in stages:
            status['current']=stage;write(root/'pipeline.json',status)
            if any(digest(Path(p))!=sha for p,sha in sourcehashes.items()):raise RuntimeError('Pipeline source changed')
            print('START',stage,flush=True)
            worker=subprocess.Popen([python,'-u',str(ROOT/'scripts/checkpoint_resources.py'),'--output',str(root/(stage+'-guard')),'--',*argv],
                                     cwd=ROOT,env=env,start_new_session=True)
            code=worker.wait();worker=None
            if code:raise RuntimeError('Guard/worker failed in stage '+stage+f' (exit {code})')
            status['stages'].append({'stage':stage,**completed(root,stage),'completed':datetime.now().astimezone().isoformat()})
            write(root/'pipeline.json',status);print('DONE',stage,flush=True)
        status['current']='analysis';write(root/'pipeline.json',status)
        subprocess.run([str(ROOT/'.venv-rl/bin/python'),str(ROOT/'scripts/analyze_direct_finetune.py'),'--output',str(root)],cwd=ROOT,env=env,check=True)
        status.update(status='complete',current=None,finished=datetime.now().astimezone().isoformat())
        write(root/'pipeline.json',status);print('COMPLETE',root/'REPORT.md',flush=True)
    except BaseException:
        status.update(status='failed',error=traceback.format_exc());write(root/'pipeline.json',status);raise
    finally:
        if worker is not None and worker.poll() is None:
            worker.send_signal(signal.SIGTERM)
            # Guard owns the GPU worker and must finish its bounded cleanup + exit observation.
            end=time.monotonic()+100
            while worker.poll() is None and time.monotonic()<end:time.sleep(.2)
            if worker.poll() is None:raise RuntimeError('Resource guard did not finish after supervisor interruption')

if __name__=='__main__':main()
