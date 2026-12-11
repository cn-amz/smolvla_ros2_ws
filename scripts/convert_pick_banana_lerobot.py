#!/usr/bin/env python3
"""Read-only raw GELLO audit and two-RGB, seven-dimensional LeRobot v3 conversion."""
import argparse,collections,functools,hashlib,io,json,os,shutil,time
from pathlib import Path
import numpy as np
CAMERAS=('wrist_d435i','external')
KEYS=('observation.images.wrist_rgb','observation.images.external_rgb')
TASK='pick the banana and place it on the white paper'
ROOT=Path(__file__).resolve().parents[1]
NORM=ROOT.parent/'gello_teleop/smolvla_edge_pick_banana_gripper_smolvla_50ep_015000steps_7d_rtc_20260818/onnx/norm.npz'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
 path=Path(path);temp=path.with_suffix('.tmp')
 with temp.open('w') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 temp.replace(path)
def safe_path(session,relative):
 path=(session/relative).resolve()
 if not path.is_relative_to(session.resolve()):raise ValueError('source path escapes session')
 return path

def state_action(tick):
 q=np.asarray((tick.get('robot') or {}).get('q_rad',[]),dtype=np.float64)
 target=np.asarray(tick.get('requested_q_rad',[]),dtype=np.float64)
 cmd=float(tick['gripper_ctrl_0_255'])/255
 g=(tick.get('gripper') or {}).get('position_0_1000')
 measured=g is not None;closure=1-float(g)/1000 if measured else cmd
 if q.shape!=(6,) or target.shape!=(6,) or not np.isfinite(np.r_[q,target,cmd,closure]).all() or not 0<=cmd<=1 or not 0<=closure<=1:raise ValueError('invalid joint/gripper value')
 return np.r_[q,closure].astype(np.float32),np.r_[target,cmd].astype(np.float32),measured

def check_camera_time(tick_ns,camera_ns):
 if camera_ns>tick_ns:raise ValueError('camera reference is from future')
 return tick_ns-camera_ns

def session_records(session):
 metadata=json.loads((session/'session.json').read_text())
 if metadata.get('format_version')!=2 or metadata['metadata']['control_frequency_hz']!=50:raise ValueError('expected raw v2 at nominal50Hz')
 events=[json.loads(s) for s in (session/'events.jsonl').read_text().splitlines() if s.strip()]
 indexes={name:{} for name in CAMERAS};ticks=[]
 for line,event in enumerate(events):
  for name in CAMERAS:
   if event['kind']==name+'_frame':
    fid=event['frame_id']
    if fid in indexes[name]:raise ValueError('duplicate camera frame id')
    indexes[name][fid]=event
  if event['kind']=='control_tick':ticks.append((line,event))
 records=[];excluded=[];ages={name:[] for name in CAMERAS};seen_valid=False;ended=False
 for line,tick in ticks:
  if not tick.get('engaged'):
   if seen_valid:ended=True
   excluded.append(dict(event_line=line,reason='not_engaged'));continue
  if ended:raise ValueError('multiple engaged segments require explicit episode splitting')
  refs=tick.get('camera_frame_ids') or {}
  if any(refs.get(name) is None for name in CAMERAS):
   if seen_valid:raise ValueError('missing camera inside episode; refuse time compression')
   excluded.append(dict(event_line=line,reason='leading_camera_unavailable'));continue
  seen_valid=True;s,a,measured=state_action(tick);frames=[]
  for name in CAMERAS:
   frame=indexes[name][refs[name]];path=safe_path(session,frame['rgb_path'])
   if not path.is_file():raise FileNotFoundError(path)
   ages[name].append(check_camera_time(tick['host_timestamp_ns'],frame['host_timestamp_ns']))
   frames.append(frame)
  records.append(dict(event_line=line,tick=tick,state=s,action=a,measured=measured,frames=frames))
 if not records:raise ValueError('no valid frames')
 times=np.array([r['tick']['host_timestamp_ns'] for r in records],np.int64)
 if np.any(np.diff(times)<=0):raise ValueError('non-monotonic control timestamps')
 report=dict(session=session.name,frames=len(records),excluded=excluded,missing_gripper_measurements=sum(not r['measured'] for r in records),phases=dict(collections.Counter(r['tick']['phase'] for r in records)),tick_interval_ms_percentiles=np.percentile(np.diff(times)/1e6,[0,50,95,99,100]).tolist(),camera_age_ms_percentiles={k:np.percentile(np.array(v)/1e6,[0,50,95,99,100]).tolist() for k,v in ages.items()},source_metadata_sha256={name:sha(session/name) for name in ['session.json','events.jsonl','camera_calibration.json','external_camera.json','summary.json']})
 return records,report

def audit(source,evidence):
 sessions=sorted(p for p in source.iterdir() if p.is_dir() and p.name.startswith('session_'))
 if len(sessions)!=50:raise ValueError('expected50 source sessions')
 reports=[];states=[];actions=[]
 for session in sessions:
  records,report=session_records(session);reports.append(report);states.extend(r['state'] for r in records);actions.extend(r['action'] for r in records)
 norm=np.load(NORM);diff={};stats={}
 for name,values in [('state',states),('action',actions)]:
  values=np.asarray(values,dtype=np.float64)
  for stat in ['mean','std']:
   actual=getattr(values,stat)(axis=0);key=name+'_'+stat;stats[key]=actual.tolist();diff[key]=float(np.max(np.abs(actual-norm[key])))
 if len(states)!=59980 or max(diff.values())>1e-4:raise ValueError('raw data not consistent with deployed dataset statistics')
 report=dict(source=str(source),episodes=len(reports),frames=len(states),nominal_fps=50,task=TASK,sessions=reports,statistics=stats,export_norm_sha256=sha(NORM),export_norm_max_abs_difference=diff,gripper_convention='state=1-measured_openness/1000; action=command/255; missing state uses command and flag',camera_order=dict(zip(KEYS,CAMERAS)),timeline='recorded engaged control order incl ramping, nominal50Hz; no resampling; original host timestamps preserved',server_preprocessing_verified=False)
 write(evidence/'audit.json',report);return sessions,report

def convert(source,output,evidence,smoke=False):
 from lerobot.datasets import CODEBASE_VERSION
 from lerobot.datasets.lerobot_dataset import LeRobotDataset
 from lerobot.configs.video import RGBEncoderConfig
 if CODEBASE_VERSION!='v3.0':raise ValueError('requires installed v3.0 dataset writer')
 if output.exists():raise FileExistsError(output)
 if not smoke and not output.name.endswith('.partial'):raise ValueError('full conversion must use .partial staging directory')
 if shutil.disk_usage(output.parent).free<10*1024**3:raise RuntimeError('need10GiB free')
 sessions,report=audit(source,evidence)
 if smoke:sessions=sessions[:1]
 features={k:{'dtype':'video','shape':(480,640,3),'names':['height','width','channel']} for k in KEYS}
 joints=['shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3','gripper_closure']
 features.update({'observation.state':{'dtype':'float32','shape':(7,),'names':joints},'action':{'dtype':'float32','shape':(7,),'names':joints},'source.timestamp_ns':{'dtype':'int64','shape':(1,),'names':None},'source.event_line':{'dtype':'int64','shape':(1,),'names':None},'source.camera_frame_ids':{'dtype':'int64','shape':(2,),'names':list(CAMERAS)},'source.camera_timestamp_ns':{'dtype':'int64','shape':(2,),'names':list(CAMERAS)},'source.gripper_measured':{'dtype':'int64','shape':(1,),'names':None}})
 dataset=LeRobotDataset.create('local/pick_banana_50ep_closure',fps=50,features=features,root=output,robot_type='ur5_gello',use_videos=True,video_backend='pyav',rgb_encoder=RGBEncoderConfig(vcodec='h264',pix_fmt='yuv420p',crf=18,preset='fast'),streaming_encoding=True,encoder_threads=2,encoder_queue_maxsize=8)
 (output/'INCOMPLETE').write_text('Do not train: conversion and full validation must finish before publication.\n')
 hashes={};mapping=[];began=time.time();total=0
 @functools.lru_cache(maxsize=16)
 def rgb(path):
  blob=path.read_bytes();array=np.load(io.BytesIO(blob),allow_pickle=False)
  if array.shape!=(480,640,3) or array.dtype!=np.uint8:raise ValueError('unexpected RGB layout '+str(path))
  hashes[str(path.relative_to(source))]=hashlib.sha256(blob).hexdigest();return array
 try:
  for episode,session in enumerate(sessions):
   records,_=session_records(session)
   if smoke:records=records[:8]
   for r in records:
    tick=r['tick'];frame={'observation.state':r['state'],'action':r['action'],'task':TASK,'source.timestamp_ns':np.array([tick['host_timestamp_ns']],np.int64),'source.event_line':np.array([r['event_line']],np.int64),'source.camera_frame_ids':np.array([f['frame_id'] for f in r['frames']],np.int64),'source.camera_timestamp_ns':np.array([f['host_timestamp_ns'] for f in r['frames']],np.int64),'source.gripper_measured':np.array([r['measured']],np.int64)}
    for key,f in zip(KEYS,r['frames']):frame[key]=rgb(safe_path(session,f['rgb_path']))
    dataset.add_frame(frame)
   dataset.save_episode();total+=len(records);mapping.append(dict(episode_index=episode,session=session.name,frames=len(records)))
   write(evidence/('smoke-progress.json' if smoke else 'progress.json'),dict(status='converting',episodes=episode+1,frames=total,wall_s=time.time()-began,output=str(output)))
   print(json.dumps(dict(episode=episode,session=session.name,frames=total,wall_s=round(time.time()-began,1))),flush=True)
  dataset.finalize()
  write(evidence/('smoke-source-images.json' if smoke else 'source-images.json'),hashes)
  write(output/'conversion.json',dict(protocol='gello_closure_rgb_v1',episodes=mapping,raw_source=str(source),smoke=smoke,script_sha256=sha(__file__),task=TASK,depth='not used by this two-RGB policy; original depth retained read-only',rgb='original orientation/resolution/RGB; H264 CRF18 yuv420p is lossy',audit_path=str(evidence/'audit.json')))
  write(evidence/('smoke-progress.json' if smoke else 'progress.json'),dict(status='converted_needs_validation',episodes=len(mapping),frames=total,wall_s=time.time()-began,output=str(output)))
 except BaseException:
  write(evidence/('smoke-progress.json' if smoke else 'progress.json'),dict(status='failed_partial_do_not_train',episodes=len(mapping),frames=total,output=str(output)))
  raise

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=Path('/media/kaly-guo/gello_data/pick_banana'));p.add_argument('--output',type=Path);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--audit-only',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();a.evidence.mkdir(parents=True,exist_ok=True)
 if a.audit_only:audit(a.source.resolve(),a.evidence.resolve())
 else:
  if a.output is None:p.error('--output is required')
  a.output.parent.mkdir(parents=True,exist_ok=True);convert(a.source.resolve(),a.output.resolve(),a.evidence.resolve(),a.smoke)
if __name__=='__main__':main()
