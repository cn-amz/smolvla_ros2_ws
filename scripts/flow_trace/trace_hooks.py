"""Opt-in timing wrappers loaded only by the diagnostic launcher's PYTHONPATH.
No original gello/ROS packages are edited. Values/exceptions pass through.
Nested spans overlap; never sum inclusive durations across stages.
"""
import atexit,functools,importlib.abc,importlib.machinery,json,os,sys,threading,time
from pathlib import Path
EVENTS=[];DROPPED=0;LIMIT=250000;LOCAL=threading.local()
TARGETS={
 'smolvla_mujoco_bridge.softbody_environment':{'SoftBodyEnvironment':['step']},
 'smolvla_mujoco_bridge.scene':{'FruitScene':['rgb_pair','render_viewer']},
 'smolvla_mujoco_bridge.bridge_node':{'':['encode_rgb_jpeg'],'MuJoCoFruitBridge':['_publish_images','_publish_state','_on_trajectory']},
 'smolvla_policy_client.shared_observation':{'SharedMemoryObservationCache':['_refresh','snapshot','current_state']},
 'smolvla_policy_client.recovery':{'SessionWorker':['submit','take_result']},
 'smolvla_policy_client.ros_backend':{'RosActionBackend':['step','hold']},
 'smolvla_edge_deploy.edge.inference_worker':{'SharedObservationMailbox':['publish','snapshot_after'],'InferenceWorkerHandle':['submit','take_result']},
 'smolvla_edge_deploy.edge.runtime':{'SmolVLARuntime':['compute_action_chunk_full','_frame','encode_prefix','denoise_step']},
 'smolvla_edge_deploy.edge.audit':{'JsonlAuditWriter':['write','close']},
 'rclpy.publisher':{'Publisher':['publish']},
}

def emit(event):
 global DROPPED
 if len(EVENTS)<LIMIT:EVENTS.append(event)
 else:DROPPED+=1

def metadata(args,result):
 out={}
 # No RGB pixels, action arrays, environment secrets or model data are logged.
 for value in list(args[1:])+[result]:
  if hasattr(value,'observation'):
   out.update(request_id=int(value.request_id),observed_ns=int(value.observation.observed_ns),requested_ns=int(value.requested_ns),cam1_captured_ns=int(value.observation.cam1.captured_ns),cam2_captured_ns=int(value.observation.cam2.captured_ns))
  if hasattr(value,'finished_ns'):
   for key in ['request_id','observed_ns','requested_ns','started_ns','finished_ns','cam1_captured_ns','cam2_captured_ns','inference_delay_steps']:
    v=getattr(value,key,None)
    if v is not None:out[key]=int(v)
  if hasattr(value,'header'):
   stamp=value.header.stamp;out['source_ros_ns']=int(stamp.sec)*10**9+int(stamp.nanosec)
  if hasattr(value,'cam1') and hasattr(value,'observed_ns'):
   out.update(observed_ns=int(value.observed_ns),cam1_captured_ns=int(value.cam1.captured_ns),cam2_captured_ns=int(value.cam2.captured_ns))
 if args and hasattr(args[0],'_cached'):
  cached=args[0]._cached
  if cached is not None:
   for key in ['generation','wrist_captured_ns','external_captured_ns','wrist_received_ns','external_received_ns']:
    out[key]=int(getattr(cached,key))
 if isinstance(result,tuple) and len(result)==2 and hasattr(result[1],'observation'):
  out.update(metadata((None,result[1]),None))
 if isinstance(result,bool):out['accepted']=result
 return out

def wrap(original,name,sink=emit):
 @functools.wraps(original)
 def measured(*args,**kwargs):
  start=time.monotonic_ns();cpu=time.thread_time_ns();result=None;error=None
  try:
   result=original(*args,**kwargs);return result
  except BaseException as exc:
   error=type(exc).__name__;raise
  finally:
   end=time.monotonic_ns();used=time.thread_time_ns()-cpu
   # The two empty poll loops otherwise dominate the trace without information.
   skip=(name.endswith('.take_result') or name.endswith('.snapshot_after')) and result is None and end-start<1_000_000 and error is None
   if not skip:
    event=dict(stage=name,start_ns=start,end_ns=end,cpu_ns=used,tid=threading.get_native_id())
    if error:event['error']=error
    try:event.update(metadata(args,result))
    except Exception:pass
    if args and name.endswith('Publisher.publish'):
     try:event['topic']=args[0].topic_name
     except Exception:pass
    if name.endswith('SessionWorker.take_result'):
     event['delivered_result']=result is not None
    if args and name.endswith('SoftBodyEnvironment.step'):
     event['rejected_substeps_total']=args[0].rejected_substeps
    sink(event)
 return measured

def instrument(module):
 if module.__name__=='smolvla_mujoco_bridge.bridge_node':
  if os.environ.get('SMOLVLA_TRACE_EXECUTOR_DETAIL')=='1':
   from executor_probe import install as install_executor_probe
   install_executor_probe()
  if os.environ.get('SMOLVLA_TRACE_REMOVE_COMMAND_EVENTS')=='1':
   original_init=module.MuJoCoFruitBridge.__init__
   def probe_init(self,*args,**kwargs):
    original_init(self,*args,**kwargs)
    for subscription in [self._trajectory_subscription,self._gripper_subscription]:
     for event in subscription.event_handlers:self.remove_waitable(event)
   module.MuJoCoFruitBridge.__init__=probe_init
  executor_mode=os.environ.get('SMOLVLA_TRACE_BRIDGE_EXECUTOR')
  if executor_mode in ('single','multi1','multi2'):
   from rclpy.executors import SingleThreadedExecutor,MultiThreadedExecutor
   def diagnostic_executor(**kwargs):
    return (SingleThreadedExecutor() if executor_mode=='single' else
            MultiThreadedExecutor(num_threads=int(executor_mode[-1])))
   if hasattr(module,'create_bridge_executor'):
    module.create_bridge_executor=diagnostic_executor
   else:
    module.MultiThreadedExecutor=diagnostic_executor
  if os.environ.get('SMOLVLA_TRACE_STACKS')=='1':
   def stacks():
    while True:
     time.sleep(.05)
     frames=sys._current_frames()
     names={t.ident:(t.native_id,t.name) for t in threading.enumerate()}
     for ident,frame in frames.items():
      tid,name=names.get(ident,(0,'unknown'))
      if name=='flow-stack-sampler':continue
      stack=[]
      for _ in range(12):
       if frame is None:break
       stack.append([frame.f_code.co_filename,frame.f_code.co_name,frame.f_lineno]);frame=frame.f_back
      now=time.monotonic_ns()
      emit(dict(stage='thread.stack',start_ns=now,end_ns=now,cpu_ns=0,tid=tid,thread_name=name,stack=stack))
   threading.Thread(target=stacks,name='flow-stack-sampler',daemon=True).start()
 for classname,methods in TARGETS[module.__name__].items():
  obj=getattr(module,classname) if classname else module
  for method in methods:
   original=getattr(obj,method)
   setattr(obj,method,wrap(original,module.__name__+'.'+(classname+'.' if classname else '')+method))

class Loader(importlib.abc.Loader):
 def __init__(self,original):self.original=original
 def create_module(self,spec):return self.original.create_module(spec)
 def exec_module(self,module):self.original.exec_module(module);instrument(module)
class Finder(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname not in TARGETS:return None
  spec=importlib.machinery.PathFinder.find_spec(fullname,path)
  if spec and spec.loader:spec.loader=Loader(spec.loader)
  return spec

def flush():
 if not EVENTS:return
 folder=Path(os.environ['SMOLVLA_TRACE_DIR']);folder.mkdir(parents=True,exist_ok=True)
 with (folder/f'python-{os.getpid()}.jsonl').open('w') as stream:
  stream.write(json.dumps(dict(kind='metadata',pid=os.getpid(),python=sys.executable,clock='CLOCK_MONOTONIC',bridge_executor=os.environ.get('SMOLVLA_TRACE_BRIDGE_EXECUTOR','default'),dropped=DROPPED))+'\n')
  for event in EVENTS:stream.write(json.dumps(event)+'\n')

def install():
 sys.meta_path.insert(0,Finder())
 # multiprocessing spawn exits via its own finalizers rather than normal atexit.
 from multiprocessing.util import Finalize
 Finalize(None,flush,exitpriority=-100)
 atexit.register(flush)
