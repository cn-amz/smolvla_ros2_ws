"""Audit completed resource probe and write compact reproducible metrics."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def summarize(folder):
    summary=json.loads((folder/'summary.json').read_text())
    resources=[json.loads(x) for x in (folder/'resources.jsonl').read_text().splitlines()]
    audit=dict(status=summary['status'],episodes=[],resource_samples=len(resources),
               resource_errors=[r for r in resources if 'error' in r])
    infer=[]; steps=[]; transitions=[]
    for entry in summary['episodes']:
        ep=entry['episode']
        physics=[json.loads(x) for x in (folder/f'episode_{ep:02d}_physics.jsonl').read_text().splitlines()]
        rows=[json.loads(x) for x in (folder/f'episode_{ep:02d}_transitions.jsonl').read_text().splitlines()]
        initial=json.loads((folder/f'episode_{ep:02d}_initial.json').read_text())
        times=np.asarray([x['sim_time'] for x in physics])
        time_error=float(np.max(np.abs(times-initial['sim_time']-np.arange(1,len(times)+1)*.01)))
        finite=all(np.isfinite(x['state']+x['arm_qdot']+x['banana_center']+x['raw_action']+x['applied_ctrl']).all() for x in physics)
        rec=dict(episode=ep,physics_rows=len(physics),transition_rows=len(rows),
                 max_clock_error_s=time_error,finite=finite,
                 camera_frames=len(list((folder/f'episode_{ep:02d}_images').glob('*.jpg'))),
                 peak_left_force_n=max(x['pad_banana_normal_force_abs_sum_n']['left_pad'] for x in physics),
                 peak_right_force_n=max(x['pad_banana_normal_force_abs_sum_n']['right_pad'] for x in physics),
                 max_clearance_m=max(x['banana_bottom_clearance_m'] for x in physics))
        held=longest=0
        for x in physics:
            supported=x['pad_banana_contacts']['left_pad']>0 and x['pad_banana_contacts']['right_pad']>0
            held=held+1 if x['banana_bottom_clearance_m']>=.03 and x['banana_table_contacts']==0 and supported else 0
            longest=max(held,longest)
        rec['longest_30mm_bilateral_contact_hold_s']=longest*.01
        assert len(physics)==5*len(rows)==entry['bridge_steps']
        assert finite and time_error<1e-7
        assert rec['camera_frames']==(len(rows)+9)//10
        audit['episodes'].append(rec)
        transitions.extend(rows)
        infer.extend(json.loads((folder/f'episode_{ep:02d}_inference.json').read_text()))
    assert summary['status']=='completed' and not audit['resource_errors']
    rollout=[r for r in resources if r['phase']=='rollout']
    total_n=sum(x['transitions'] for x in summary['episodes'])
    total_wall=sum(x['rollout_wall_s'] for x in summary['episodes'])
    speed=total_n/total_wall
    metrics=dict(transitions=total_n,bridge_steps=total_n*5,sim_seconds=total_n*.05,
        rollout_wall_s=total_wall,transitions_per_wall_s=speed,simulation_realtime_factor=speed*.05,
        sampled_gpu_peak_mib=max(r['gpu_used_mib'] for r in resources),
        rollout_gpu_peak_mib=max(r['gpu_used_mib'] for r in rollout),
        rollout_gpu_median_mib=float(np.median([r['gpu_used_mib'] for r in rollout])),
        sampled_owned_rss_peak_mib=max(r['owned_rss_sum_mib'] for r in resources),
        rollout_owned_rss_peak_mib=max(r['owned_rss_sum_mib'] for r in rollout),
        host_available_min_mib=min(r['host_available_mib'] for r in resources),
        host_swap_used_start_mib=resources[0]['host_swap_used_mib'],
        host_swap_used_end_mib=resources[-1]['host_swap_used_mib'],
        inference_ms_p50_p95=np.percentile([r['inference_s']*1000 for r in infer],[50,95]).tolist(),
        render_ms_p50_p95=np.percentile([r['render_s']*1000 for r in infer],[50,95]).tolist(),
        gpu_temperature_peak_c=max(r['gpu_temp_c'] for r in resources),
        estimated_sampling_minutes={str(n):n/speed/60 for n in [2048,20000,100000]})
    (folder/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (folder/'measured_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    keys=['wall_unix_s','monotonic_s','phase','gpu_used_mib','gpu_util_pct','gpu_temp_c','gpu_power_w',
          'owned_rss_sum_mib','host_available_mib','host_swap_used_mib']
    with (folder/'resources.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(resources)
    with (folder/'episodes.csv').open('w') as f:
        keys=['episode','transitions','sim_seconds','rollout_wall_s','transitions_per_wall_s','simulation_realtime_factor','reset_wall_s']
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(summary['episodes'])
    print(json.dumps(dict(metrics=metrics,audit=audit),indent=2))

if __name__=='__main__': summarize(Path(sys.argv[1]))
