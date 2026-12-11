"""Measure the unmodified spawned inference worker with recurrent RTC + IPC.
Fresh synthetic RGB/state at 2 Hz; optional snapshot-loaded soft-contact renderer.
No ROS/controller deadlines, no real hardware. Reports end-to-end worker latency.
"""
import argparse,json,os,subprocess,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT.parent/'gello_teleop'))

def run(a):
 import numpy as np
 from smolvla_edge_deploy.edge.inference_worker import start_inference_worker
 from smolvla_edge_deploy.edge.autonomy_types import CameraFrame,Observation,InferenceRequest
 a.output.mkdir(parents=True,exist_ok=True)
 worker=start_inference_worker(a.models,fixed_diffusion_noise_seed=0,runtime_provider='trt',trt_engine_cache_dir=a.models/'engines/ort_trt_fp32',trt_fp16=False)
 report=dict(scope=__doc__,phases=[]);rgb=np.zeros((480,640,3),np.uint8);state=np.load(a.models/'norm.npz')['state_ref'].reshape(-1)[:7]
 try:
  deadline=time.monotonic()+180
  while not worker.raise_if_failed(timeout_s=.05):
   if time.monotonic()>deadline:raise RuntimeError('worker startup timeout')
  for phase in ['alone_before','render_contact','alone_after']:
   child=None
   with tempfile.TemporaryDirectory() as tmp, (a.output/(phase+'.log')).open('w') as log:
    folder=Path(tmp);ready=folder/'ready';stop=folder/'stop';metrics=a.output/(phase+'_simulation.json')
    try:
     if phase=='render_contact':
      env=os.environ.copy();env['MUJOCO_GL']='egl'
      child=subprocess.Popen([str(ROOT/'.venv-mujoco313/bin/python'),str(ROOT/'scripts/benchmark_sim_inference_contention.py'),'--workload',phase,'--ready',str(ready),'--stop',str(stop),'--metrics',str(metrics)],env=env,stdout=log,stderr=subprocess.STDOUT)
      deadline=time.monotonic()+40
      while not ready.exists():
       if child.poll() is not None or time.monotonic()>deadline:raise RuntimeError('workload startup failed')
       time.sleep(.1)
     rows=[]
     for i in range(a.samples):
      now=time.monotonic_ns();frame=CameraFrame(rgb,now)
      worker.submit(InferenceRequest(Observation(frame,frame,state,now),now,i+1))
      deadline=time.monotonic()+5
      while True:
       result=worker.take_result()
       if result is not None:break
       worker.raise_if_failed(timeout_s=0)
       if time.monotonic()>deadline:raise RuntimeError('worker response timeout')
       time.sleep(.002)
      read=time.monotonic_ns()
      if result.observed_ns!=now:raise RuntimeError('result does not match request')
      rows.append(dict(compute_ms=(result.finished_ns-result.started_ns)/1e6,queue_ms=(result.started_ns-now)/1e6,read_ms=(read-result.finished_ns)/1e6,total_ms=(read-now)/1e6,rtc_delay_steps=result.inference_delay_steps))
      time.sleep(max(0,.5-(time.monotonic_ns()-now)/1e9))
     record=dict(phase=phase,n=len(rows),p50_p95_max_ms=np.percentile([r['total_ms'] for r in rows],[50,95,100]).tolist(),samples=rows)
    finally:
     if child is not None:
      stop.write_text('stop')
      try:child.wait(timeout=10)
      except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=10)
    if metrics.exists():record['simulation']=json.loads(metrics.read_text())
    report['phases'].append(record);(a.output/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps(record),flush=True)
 finally:worker.close()
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--samples',type=int,default=16);run(p.parse_args())
