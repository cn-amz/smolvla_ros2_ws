"""One frozen GPU model plus one patched physics child; private local pipe only."""
import json,os,signal,subprocess,sys,time,traceback,threading
from pathlib import Path
from multiprocessing import Pipe
from multiprocessing.connection import Connection
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'rl'),str(ROOT.parent/'gello_teleop')]
from banana_residual.lifecycle import watch_parent
parent_watch=watch_parent(int(os.environ.get('SMOLVLA_PARENT_PID',os.getppid())))
import numpy as np
from rl_baseline import DEFAULT_MODEL,digest,versions,write_json
from rl_probe.contracts import schedule_actions,rtc_leftover
from banana_residual.precision import validate_reference
from banana_residual.core import ResidualLimiter,SCALE,residual_scale
from banana_residual.startup import StartupProgress,verified_hashes
from banana_residual.ipc import DeadlineConnection,InfrastructureError,RemotePhysicsError,RemoteWorkerError,ProtocolError
from banana_residual.storage import RotatingJsonl,RotatingPipeLog,ArtifactRetention,StorageBudgetError,ensure_disk_space

def run(fd,output):
 progress=StartupProgress(output)
 conn=DeadlineConnection(Connection(fd));sim=None;child=None;log=None;req=None
 def interrupt(signum,frame):raise KeyboardInterrupt('owned worker interrupted')
 signal.signal(signal.SIGTERM,interrupt)
 try:
  from PIL import Image
  from smolvla_edge_deploy.edge.runtime import SmolVLARuntime
  from smolvla_edge_deploy.edge.inference_worker import FixedDiffusionNoise
  progress.set('verify_model')
  cfg=json.loads((DEFAULT_MODEL/'deploy_config.json').read_text())
  hashes,hash_report=verified_hashes(DEFAULT_MODEL,cfg['sha256'])
  precision=sys.argv[3] if len(sys.argv)>3 else 'fp32'
  if precision not in ('fp32','fp16'):raise ValueError('invalid precision')
  fp16=precision=='fp16'
  progress.set('load_tensorrt',checksum=hash_report,precision=precision)
  runtime=SmolVLARuntime(DEFAULT_MODEL,provider='trt',engines_dir=DEFAULT_MODEL/f'engines/ort_trt_{precision}',trt_fp16=fp16)
  progress.set('warmup_self_test',checksum=hash_report)
  runtime.require_provider('TensorrtExecutionProvider')
  allow_drift=len(sys.argv)>4 and sys.argv[4]=='1'
  runtime.warmup()
  reference_chunk=runtime.compute_action_chunk(runtime.ref['img1_ref'],runtime.ref['img2_ref'],runtime.ref['state_ref'],noise=runtime.ref['noise_ref'])
  reference=runtime.ref['ref_chunk'][0,:,:runtime.ACTION_DIM]*runtime.action_std+runtime.action_mean
  reference_check=validate_reference(reference_chunk,reference,precision,allow_drift)
  print('[runtime] reference_check:',json.dumps(reference_check),flush=True)
  progress.set('start_physics',checksum=hash_report)
  physics=output/'physics';physics.mkdir();policy_artifacts=output/'policy';policy_artifacts.mkdir()
  retention=ArtifactRetention(policy_artifacts,keep_recent=120)
  raw_sim,other=Pipe();sim=DeadlineConnection(raw_sim);log=RotatingPipeLog(output/'simulation.log')
  child=subprocess.Popen([str(ROOT/'.venv-mujoco313/bin/python'),str(ROOT/'scripts/rl_baseline.py'),'--child-fd',str(other.fileno()),'--output',str(physics)],pass_fds=(other.fileno(),),env={**os.environ,'MUJOCO_GL':'egl','SMOLVLA_PARENT_PID':str(os.getpid()),'SMOLVLA_SOFTBODY_FAILURE_DIR':str(output/'physics_failures')},stdout=log,stderr=subprocess.STDOUT)
  other.close();log.seal()
  def checked(r):
   if log.error is not None:raise log.error
   if not r['ok']:
    kind=r.get('worker_kind')
    error=RemotePhysicsError if kind=='physics' else InfrastructureError if kind=='infrastructure' else RemoteWorkerError
    raise error(r['error'])
   return r
  hello=checked(sim.recv(timeout=90));sid=0
  def request(command,**kw):
   nonlocal sid
   sid+=1;r=sim.request(dict(command=command,request_id=sid,**kw),timeout=90)
   if r.get('request_id')!=sid:raise ProtocolError('physics request mismatch')
   return checked(r)
  arm_multiplier=float(os.environ.get('SMOLVLA_ARM_RESIDUAL_MULTIPLIER','1'))
  residual_scale(1.,arm_multiplier)
  manifest=dict(arm_residual_multiplier=arm_multiplier,model=str(DEFAULT_MODEL),model_hashes=hashes,trt_fp16=fp16,precision=precision,reference_check=reference_check,providers=runtime.sess_g1.get_providers(),runtime=versions(),simulation=hello,mode='synchronous privileged lift-only',base_seed=0,checksum_verification=hash_report,artifact_policy=dict(chunks_retained=120,log_segment_bytes=8*1024**2,log_backups=3))
  write_json(output/'worker_manifest.json',manifest);progress.close('ready');conn.send(dict(ok=True,manifest=manifest),timeout=10)
  episode=-1;k=0;prev=None;prev_ns=None;observed_ns=None;chunk=None;noise=None;limiter=ResidualLimiter()
  def prepare():
   nonlocal prev,prev_ns,chunk,observed_ns
   t=time.perf_counter()
   if k%10==0:
    obs=request('observe');now=k*50_000_000
    prev,chunk=runtime.compute_action_chunk_full(obs['wrist'],obs['external'],obs['state'],noise=noise.for_inference(),prev_chunk_left_over=rtc_leftover(prev,prev_ns,now),inference_delay=0)
    if not np.isfinite(prev).all() or not np.isfinite(chunk).all():raise RuntimeError('nonfinite policy output')
    prev_ns=now;observed_ns=now
    tag=f'e{episode:04d}_t{k:04d}'
    ensure_disk_space(policy_artifacts,required_bytes=4*1024**2)
    np.savez_compressed(policy_artifacts/(tag+'.npz'),state=obs['state'],chunk=chunk,normalized=prev)
    Image.fromarray(np.concatenate([obs['wrist'],obs['external']],axis=1)).save(policy_artifacts/(tag+'.jpg'),quality=90)
    retention.register([policy_artifacts/(tag+'.npz'),policy_artifacts/(tag+'.jpg')])
   return schedule_actions(chunk,observed_ns,k*50_000_000),time.perf_counter()-t
  with RotatingJsonl(output/'worker_transitions.jsonl') as trace:
   while True:
    req=conn.recv(timeout=180);command=req['command'];rid=req['request_id'];runid=req['run_id']
    if command=='close':conn.send(dict(ok=True,request_id=rid,run_id=runid));break
    if command=='reset':
     episode=req['episode'];k=0;prev=None;prev_ns=None;chunk=None;limiter=ResidualLimiter(residual_scale(req.get('residual_gain',1.),arm_multiplier));noise=FixedDiffusionNoise(req.get('base_seed',0),50,32)
     reset=request('reset',episode=episode,contact_guard=req.get('contact_guard',False),model_validity_limits=req.get('model_validity_limits',True));request('observe');base,infer_s=prepare()
     reply=dict(metrics=reset['metrics'],base=base,rows=[],residual=np.zeros((5,7),np.float32),inference_s=infer_s)
    elif command=='step':
     if req['episode']!=episode:raise ValueError('cross-episode request')
     target,residual=limiter.apply(base,req['action'])
     result=request('step',episode=episode,transition=k,actions=target,include_rows=True)
     # Observation records executed action relative to the frozen base, including guard overrides.
     residual=np.asarray([row['applied_ctrl'] for row in result['rows']])-base[:len(result['rows'])]
     k+=1
     if result.get('model_limit'): infer_s=0.  # terminal observation is never bootstrapped
     else: base,infer_s=prepare()
     reply=dict(metrics=result['metrics'],rows=result['rows'],base=base,residual=residual,inference_s=infer_s,model_limit=result.get('model_limit'))
     trace.write(json.dumps(dict(episode=episode,transition=k,requested_residual=np.asarray(req['action']).tolist(),executed_residual=residual.tolist(),inference_s=infer_s))+'\n');trace.flush()
    else:raise ValueError(command)
    conn.send(dict(ok=True,request_id=rid,run_id=runid,episode=episode,**reply))
 except BaseException as exc:
  progress.close('failed')
  error=traceback.format_exc()
  try:conn.send(dict(ok=False,error=error,worker_kind='physics' if isinstance(exc,RemotePhysicsError) else 'infrastructure' if isinstance(exc,InfrastructureError) else 'storage' if isinstance(exc,StorageBudgetError) or isinstance(exc,OSError) and exc.errno in (28,122) else 'application',request_id=(req or {}).get('request_id'),run_id=(req or {}).get('run_id')),timeout=2)
  except (OSError,EOFError,InfrastructureError):pass
  try:(output/'worker_failure.txt').write_text(error)
  except OSError:pass
  raise
 finally:
  parent_watch.set()
  if child is not None and child.poll() is None:
   try:
    sim.request(dict(command='close',request_id=-1),timeout=2)
    child.wait(timeout=5)
   except Exception:
    child.terminate()
    try:child.wait(timeout=2)
    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=2)
  if sim:sim.close()
  if log:log.close()
  conn.close()

if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
