"""Summarise buffered spans and request timestamps; inclusive spans overlap.
CPU residual is NOT synonymous with IO wait: it includes GPU, GIL, locks,
scheduler delay, and sleep. /proc runqueue time identifies runnable CPU delay.
"""
import argparse,collections,json
from pathlib import Path
import numpy as np

def analyze(folder):
 events=[];meta=[]
 for path in (folder/'spans').glob('*.jsonl'):
  rows=[json.loads(line) for line in path.read_text().splitlines()];header=rows[0];meta.append(header)
  for row in rows[1:]:row['pid']=header['pid'];events.append(row)
 submissions=[e for e in events if e['stage'].endswith('SessionWorker.submit')]
 if not submissions:raise RuntimeError('No controller submits traced')
 lo=min(e['start_ns'] for e in submissions)
 control=[e for e in events if 'smolvla_policy_client' in e['stage'] and e['end_ns']>=lo]
 hi=max(e['end_ns'] for e in control)
 selected=[e for e in events if lo<=e['start_ns']<=hi]
 groups=collections.defaultdict(list)
 for e in selected:groups[e['stage']].append(e)
 stats={}
 for name,rows in groups.items():
  wall=np.array([(e['end_ns']-e['start_ns'])/1e6 for e in rows]);cpu=np.array([e['cpu_ns']/1e6 for e in rows])
  stats[name]=dict(n=len(rows),wall_p50_p95_max_ms=np.percentile(wall,[50,95,100]).tolist(),cpu_p50_p95_max_ms=np.percentile(cpu,[50,95,100]).tolist(),aggregate_thread_cpu_fraction=float(cpu.sum()/wall.sum()) if wall.sum() else 0)
 requests=[]
 for e in selected:
  if not e['stage'].endswith('InferenceWorkerHandle.take_result') or 'finished_ns' not in e:continue
  match=[s for s in submissions if s.get('observed_ns')==e.get('observed_ns') and s.get('request_id')==e.get('request_id') and s['start_ns']<=e['end_ns']]
  if not match:continue
  submit=max(match,key=lambda x:x['start_ns'])
  outer=[x for x in selected if x['stage'].endswith('SessionWorker.take_result') and x['pid']==e['pid'] and x['start_ns']<=e['start_ns'] and x['end_ns']>=e['end_ns']]
  delivered=any('finished_ns' in x for x in outer) if outer else None
  requests.append(dict(delivered_to_controller=delivered,request_id=e['request_id'],observed_ns=e['observed_ns'],submit_ns=submit['start_ns'],read_ns=e['end_ns'],observation_age_at_submit_ms=(submit['start_ns']-e['observed_ns'])/1e6,submit_to_worker_start_ms=(e['started_ns']-submit['start_ns'])/1e6,worker_compute_ms=(e['finished_ns']-e['started_ns'])/1e6,finish_to_read_ms=(e['end_ns']-e['finished_ns'])/1e6,total_ms=(e['end_ns']-e['observed_ns'])/1e6))
 # A pair shares one source stamp; compare the end of its last publish with
 # entry to its last callback. This is a pair-level span, not per-camera DDS time.
 published=collections.defaultdict(list);received=collections.defaultdict(list)
 for e in selected:
  if e.get('source_ros_ns',0)>0:
   if e['stage']=='rclpy.publisher.Publisher.publish' and '/camera/' in e.get('topic',''):
    published[e['source_ros_ns']].append(e['end_ns'])
   if e['stage']=='relay.image_callback':received[e['source_ros_ns']].append(e['start_ns'])
 transport=[]
 for stamp,ends in published.items():
  starts=received.get(stamp,[])
  if len(ends)==2 and len(starts)==2:
   transport.append(dict(source_ros_ns=stamp,last_publish_to_last_receive_ms=(max(starts)-max(ends))/1e6))
 counters={};thread_totals=collections.defaultdict(lambda:dict(run_ns=0,runqueue_ns=0,voluntary=0,involuntary=0));io_totals=collections.defaultdict(collections.Counter)
 for line in (folder/'proc.jsonl').open():
  sample=json.loads(line);t=sample['monotonic_ns']
  for p in sample['processes']:
   pid=p['pid'];last=counters.get(pid)
   if last and lo<=last[0]<=t<=hi:
    for key,value in p['io'].items():io_totals[pid][key]+=max(0,value-last[1]['io'].get(key,value))
    old={v['tid']:v for v in last[1]['tasks']}
    for task in p['tasks']:
     tid=task['tid'];previous=old.get(tid)
     if previous:
      dest=thread_totals[(pid,tid,task['name'])]
      for key in dest:dest[key]+=max(0,task[key]-previous[key])
   counters[pid]=(t,p)
 threads=[dict(pid=pid,tid=tid,name=name,**value) for (pid,tid,name),value in thread_totals.items()]
 threads.sort(key=lambda t:t['run_ns'],reverse=True)
 report=dict(frame_pair_transport=transport,window_ns=[lo,hi],window_s=(hi-lo)/1e9,metadata=meta,stages=stats,requests=sorted(requests,key=lambda r:r['total_ms'],reverse=True),threads=threads,io=dict(io_totals),limitations=__doc__)
 (folder/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
 # Chrome/Perfetto-compatible timeline; absolute monotonic timestamps in us.
 timeline=[dict(name=e['stage'],ph='X',ts=e['start_ns']/1000,dur=(e['end_ns']-e['start_ns'])/1000,pid=e['pid'],tid=e['tid'],args={k:v for k,v in e.items() if k not in ('stage','start_ns','end_ns','pid','tid')}) for e in selected]
 (folder/'timeline.json').write_text(json.dumps(dict(traceEvents=timeline)))
 for name,value in stats.items():print(name, 'wall',np.round(value['wall_p50_p95_max_ms'],2),'cpu',np.round(value['cpu_p50_p95_max_ms'],2))
 print('SLOW REQUESTS',json.dumps(report['requests'][:4],indent=2));print('TOP THREADS',json.dumps(threads[:12],indent=2));print('IO',json.dumps(report['io']))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);analyze(p.parse_args().folder)
