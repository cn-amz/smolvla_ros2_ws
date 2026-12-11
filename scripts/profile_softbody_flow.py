"""Run an isolated simulated ROS session with opt-in buffered span traces and
/proc CPU scheduling/IO counters. Never sends commands to real hardware.
Launch from the policy Conda environment after sourcing ROS and install/setup.
"""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def processes(roots):
    stats={}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:
            line=(entry/'stat').read_text();rest=line[line.rfind(')')+2:].split()
            stats[int(entry.name)]=(int(rest[1]),line[line.find('(')+1:line.rfind(')')])
        except (OSError,ValueError,IndexError):continue
    keep=set(roots)
    while True:
        more={pid for pid,(parent,_) in stats.items() if parent in keep}
        if more<=keep:break
        keep.update(more)
    return [(pid,*stats[pid]) for pid in keep if pid in stats]

def sample(roots):
    rows=[]
    for pid,parent,comm in processes(roots):
        p=Path('/proc')/str(pid)
        try:
            io={k:int(v) for k,v in (line.split(':') for line in (p/'io').read_text().splitlines())}
            tasks=[]
            for task in (p/'task').iterdir():
                try:
                    run,wait,slices=map(int,(task/'schedstat').read_text().split())
                    status=dict(line.split(':',1) for line in (task/'status').read_text().splitlines() if ':' in line)
                    tasks.append(dict(tid=int(task.name),name=status['Name'].strip(),run_ns=run,runqueue_ns=wait,slices=slices,voluntary=int(status.get('voluntary_ctxt_switches','0')),involuntary=int(status.get('nonvoluntary_ctxt_switches','0')),wchan=(task/'wchan').read_text().strip()))
                except (OSError,ValueError):continue
            rows.append(dict(pid=pid,parent=parent,comm=comm,io=io,tasks=tasks))
        except (OSError,ValueError):continue
    return dict(monotonic_ns=time.monotonic_ns(),processes=rows)

def run(a):
    folder=a.output.resolve();folder.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(ROS_DOMAIN_ID='86',MUJOCO_GL='egl')
    if a.native_samples:
        if a.no_trace:raise ValueError('native samples require trace hooks')
        env['SMOLVLA_TRACE_PTRACER_PID']=str(os.getpid())
        env['SMOLVLA_TRACE_EXECUTOR_DETAIL']='1'
    if not a.no_trace:
        env['SMOLVLA_TRACE_DIR']=str(folder/'spans')
        env['PYTHONPATH']=str(ROOT/'scripts/flow_trace')+os.pathsep+env.get('PYTHONPATH','')
    else:
        env.pop('SMOLVLA_TRACE_DIR',None)
    procs=[];logs=[];sampler=(folder/'proc.jsonl').open('w');gpu=None
    def launch(arguments,name):
        log=(folder/(name+'.log')).open('w');logs.append(log)
        proc=subprocess.Popen(['ros2','launch']+arguments,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True);procs.append(proc);return proc
    def tick():
        t=time.monotonic();sampler.write(json.dumps(sample([p.pid for p in procs]))+'\n');time.sleep(max(0,.2-(time.monotonic()-t)))
    try:
        gpuout=(folder/'gpu.csv').open('w');logs.append(gpuout)
        gpu=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw','--format=csv','--loop-ms=500'],stdout=gpuout,stderr=subprocess.DEVNULL)
        bridge=launch(['smolvla_mujoco_bridge','mujoco_bridge.launch.py','viewer:=false','robot_namespace:=flow_trace_test','timing_log_period_s:=1.0'],'bridge')
        deadline=time.monotonic()+30
        while '[bridge timing]' not in (folder/'bridge.log').read_text():
            if bridge.poll() is not None or time.monotonic()>deadline:raise RuntimeError('bridge startup failed')
            tick()
        policy=launch(['smolvla_policy_client','simulation_policy.launch.py','robot_namespace:=flow_trace_test','models:='+str(a.models),'runtime_provider:=trt','trt_fp16:=false','trt_engine_cache_dir:='+str(a.models/'engines/ort_trt_fp32'),'max_runtime_s:='+str(a.seconds),'log_dir:='+str(folder/'autonomy_runs'),'relay_timing_log_period_s:=1.0'],'policy')
        deadline=time.monotonic()+180+a.seconds
        native_count=0;next_native=0
        while policy.poll() is None:
            if bridge.poll() is not None:raise RuntimeError('bridge died')
            if time.monotonic()>deadline:raise RuntimeError('diagnostic deadline')
            if (native_count<a.native_samples and time.monotonic()>next_native
                    and 'starting policy control' in (folder/'policy.log').read_text()):
                bridge_pid=json.loads((folder/'spans/bridge-probe.json').read_text())['pid']
                with (folder/f'native-{native_count}.txt').open('w') as native:
                    subprocess.run(['gdb','--batch','-nx','-p',str(bridge_pid),
                        '-ex','set pagination off','-ex','thread apply all bt 18',
                        '-ex','detach'],stdout=native,stderr=subprocess.STDOUT,
                        timeout=20,env={**os.environ,'DEBUGINFOD_URLS':''})
                native_count+=1;next_native=time.monotonic()+.7
            tick()
        import re
        text=(folder/'policy.log').read_text();reasons=re.findall(r'controller stopped: (.+)',text)
        report=dict(stop_reason=reasons[-1] if reasons else 'unknown',bridge_alive=bridge.poll() is None,sensor_pauses=text.count('sensor pause:'),trace_enabled=not a.no_trace,bridge_executor=env.get('SMOLVLA_TRACE_BRIDGE_EXECUTOR','default'),scope='headless simulation ROS domain 86; original policy/thresholds, no real hardware')
        (folder/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=10)
        if gpu is not None:gpu.terminate();gpu.wait(timeout=5)
        sampler.close()
        for log in logs:log.close()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=20);p.add_argument('--no-trace',action='store_true');p.add_argument('--native-samples',type=int,default=0,help='intrusive GDB snapshots; do not use this run for latency claims');run(p.parse_args())
