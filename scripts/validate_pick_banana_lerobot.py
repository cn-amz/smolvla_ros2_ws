#!/usr/bin/env python3
"""Validate raw-to-LeRobot values, every encoded frame, and action-chunk loading."""
import argparse,json,os,time,shutil,sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa
from convert_pick_banana_lerobot import session_records,KEYS,sha,write

def validate(root,evidence,smoke=False):
 if sys.flags.optimize:raise RuntimeError('Optimized Python disables required assertions; validation refused')
 import av
 import torch
 from lerobot.datasets.lerobot_dataset import LeRobotDataset
 torch.set_num_threads(1)
 mapping=json.loads((root/'conversion.json').read_text());source=Path(mapping['raw_source'])
 tables=[pq.read_table(p) for p in sorted((root/'data').rglob('*.parquet'))]
 table=pa.concat_tables(tables).to_pandas().sort_values('index').reset_index(drop=True)
 expected_total=8 if smoke else 59980;expected_episodes=1 if smoke else 50
 assert len(table)==expected_total and len(mapping['episodes'])==expected_episodes
 assert table['index'].tolist()==list(range(expected_total))
 offsets=[];offset=0;all_states=[];all_actions=[]
 for item in mapping['episodes']:
  records,_=session_records(source/item['session'])
  if smoke:records=records[:8]
  frame=table[table.episode_index==item['episode_index']]
  assert len(frame)==len(records)==item['frames']
  assert frame['frame_index'].tolist()==list(range(len(records)))
  np.testing.assert_allclose(frame['timestamp'],np.arange(len(records))/50,rtol=0,atol=2e-6)
  states=np.stack(frame['observation.state']);actions=np.stack(frame['action'])
  np.testing.assert_array_equal(states,np.stack([r['state'] for r in records]))
  np.testing.assert_array_equal(actions,np.stack([r['action'] for r in records]))
  for name,expected in [('source.timestamp_ns',[r['tick']['host_timestamp_ns'] for r in records]),('source.event_line',[r['event_line'] for r in records]),('source.gripper_measured',[int(r['measured']) for r in records])]:
   np.testing.assert_array_equal(np.asarray(frame[name].tolist()).reshape(-1),expected)
  np.testing.assert_array_equal(np.stack(frame['source.camera_frame_ids']),np.array([[f['frame_id'] for f in r['frames']] for r in records]))
  np.testing.assert_array_equal(np.stack(frame['source.camera_timestamp_ns']),np.array([[f['host_timestamp_ns'] for f in r['frames']] for r in records]))
  all_states.extend(states);all_actions.extend(actions);offsets.append((offset,len(records),item,records));offset+=len(records)
 write(evidence/('smoke-validation-progress.json' if smoke else 'validation-progress.json'),dict(phase='numeric_all_frames_passed',frames=expected_total))
 videos=[];counts={k:0 for k in KEYS}
 for key in KEYS:
  for path in sorted((root/'videos'/key).rglob('*.mp4')):
   count=0;previous=-1
   with av.open(str(path)) as container:
    stream=container.streams.video[0];assert float(stream.average_rate)==50
    stream.codec_context.thread_count=2
    for frame in container.decode(stream):
     assert (frame.width,frame.height)==(640,480)
     assert frame.pts is not None and frame.pts>previous;previous=frame.pts;count+=1
   counts[key]+=count;videos.append(dict(file=str(path.relative_to(root)),frames=count,sha256=sha(path)))
   write(evidence/('smoke-validation-progress.json' if smoke else 'validation-progress.json'),dict(phase='decoding_all_video_frames',counts=counts,files=len(videos)))
 assert counts=={k:expected_total for k in KEYS},counts
 dataset=LeRobotDataset('local/pick_banana_50ep_closure',root=root,video_backend='pyav',delta_timestamps={'action':[i/50 for i in range(50)]})
 assert len(dataset)==expected_total
 from lerobot.utils.feature_utils import dataset_to_policy_features
 policy_features=dataset_to_policy_features(dataset.meta.features)
 assert set(policy_features)=={*KEYS,'observation.state','action'}
 batch=next(iter(torch.utils.data.DataLoader(dataset,batch_size=2,shuffle=False,num_workers=0)))
 assert tuple(batch['action'].shape)==(2,50,7) and tuple(batch['observation.state'].shape)==(2,7)
 assert all(tuple(batch[key].shape)==(2,3,480,640) for key in KEYS)
 assert torch.isfinite(batch['action']).all() and torch.isfinite(batch['observation.state']).all()
 sample_reports=[]
 # Check start, middle and last frame of every episode through actual training loader.
 for offset,length,item,records in offsets:
  for local in sorted(set([0,length//2,length-1])):
   sample=dataset[offset+local];assert tuple(sample['action'].shape)==(50,7)
   assert sample['task']=='pick the banana and place it on the white paper'
   assert sample['action_is_pad'].tolist()==[local+i>=length for i in range(50)]
   expected=np.stack([records[min(local+i,length-1)]['action'] for i in range(50)])
   np.testing.assert_array_equal(sample['action'].numpy(),expected)
   per_camera={}
   for key,event in zip(KEYS,records[local]['frames']):
    assert tuple(sample[key].shape)==(3,480,640)
    decoded=sample[key].permute(1,2,0).numpy()*255
    raw=np.load(source/item['session']/event['rgb_path'],allow_pickle=False).astype(np.float32)
    mae=float(np.mean(np.abs(decoded-raw)));assert mae<8,(item['session'],local,key,mae)
    per_camera[key]=mae
   sample_reports.append(dict(episode=item['episode_index'],frame_index=local,raw_decoded_mae=per_camera))
 result=dict(status='passed',frames=expected_total,episodes=expected_episodes,numeric_raw_equal=True,all_videos_decoded=True,video_counts=counts,training_loader_samples=len(sample_reports),action_chunk_shape=[50,7],training_batch_shape=[2,50,7],policy_feature_names=sorted(policy_features),episode_boundary_padding_verified=True,video_files=videos,camera_validation=sample_reports,dataset_info=json.loads((root/'meta/info.json').read_text()))
 write(evidence/('smoke-validation.json' if smoke else 'validation.json'),result)
 return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--publish',type=Path);a=p.parse_args();root=a.root.resolve();evidence=a.evidence.resolve()
 result=validate(root,evidence,a.smoke)
 if a.publish:
  target=a.publish.resolve()
  if a.smoke or not root.name.endswith('.partial') or target.exists():raise ValueError('invalid publication target')
  if not (root/'INCOMPLETE').exists():raise ValueError('staging marker missing')
  write(root/'VALIDATED.json',dict(status='passed',episodes=result['episodes'],frames=result['frames'],validation_report=str(evidence/'validation.json'),validation_sha256=sha(evidence/'validation.json')))
  (root/'INCOMPLETE').unlink();root.rename(target)
  write(evidence/'publication.json',dict(status='published',root=str(target),frames=result['frames'],episodes=result['episodes']))
 print(json.dumps(dict(status='passed',frames=result['frames'],episodes=result['episodes'],published=str(a.publish) if a.publish else None)),flush=True)
if __name__=='__main__':main()
