"""Frozen 15000 RTC resource/zero-residual probe. Simulation only; no ROS/hardware.
Run with smolvla_ur5e Python. Physics child uses the patched workspace runtime.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from multiprocessing import Pipe
from multiprocessing.connection import Connection

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src/smolvla_mujoco_bridge'),
                str(ROOT.parent/'gello_teleop'), str(ROOT/'rl')]
from banana_residual.lifecycle import watch_parent
_sim_watch=watch_parent(int(os.environ.get('SMOLVLA_PARENT_PID',os.getppid()))) if '--child-fd' in sys.argv else None
import numpy as np
from rl_probe.contracts import schedule_actions, require_transition_dt, rtc_leftover
from banana_residual.ipc import DeadlineConnection,InfrastructureError
from banana_residual.storage import RotatingJsonl,RotatingPipeLog,ArtifactRetention,StorageBudgetError,ensure_disk_space

DEFAULT_MODEL = ROOT.parent/'gello_teleop/smolvla_edge_pick_banana_gripper_smolvla_50ep_015000steps_7d_rtc_20260818/onnx'


def versions():
    packages = {}
    for name in ['numpy','mujoco','gymnasium','onnxruntime-gpu','torch','stable-baselines3','psutil','pillow']:
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    return dict(python=sys.executable, python_version=sys.version, packages=packages)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()


def simulation(fd, output):
    import mujoco
    from banana_residual.contact_guard import ContactGuard
    from banana_residual.core import model_limit_reason, VOLUME_LIMITS
    from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment
    from smolvla_mujoco_bridge.scene import FruitScene, DEFAULT_SCENE_PATH, DEFAULT_EXTERNAL_CAMERA_CALIBRATION
    conn = DeadlineConnection(Connection(fd))
    scene = None
    trajectory = None; trajectory_path = None; req = None
    retention = ArtifactRetention(output, keep_recent=8)
    try:
        env = SoftBodyEnvironment(scene_xml=str(DEFAULT_SCENE_PATH),
            external_camera_calibration=str(DEFAULT_EXTERNAL_CAMERA_CALIBRATION),
            domain_randomization=False, render_mode=None,
            volume_measure=os.environ.get('SMOLVLA_SOFTBODY_VOLUME_MEASURE','tetra'),
            gravity_compensation=os.environ.get('SMOLVLA_GRAVITY_COMPENSATION','none'),
            wrist_camera_convention=os.environ.get('SMOLVLA_WRIST_CAMERA_CONVENTION','legacy'))
        limits = VOLUME_LIMITS[env.volume_measure]
        ratio = .01/env.model.opt.timestep
        if not np.isclose(ratio, round(ratio)): raise ValueError('invalid physics timestep')
        env.steps_per_policy = round(ratio)
        scene = FruitScene(environment=env, viewer=False)
        m,d = env.model,env.data
        flex = {n:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_FLEX,n) for n in ['banana','left_pad','right_pad']}
        if min(flex.values()) < 0: raise ValueError('missing expected flex')
        table = m.geom('table_top').id
        fingers = {m.geom(f'ag95_{s}_finger_collision').id for s in ('left','right')}
        arm_dofs = m.jnt_dofadr[env.arm_joint_ids]
        episode = -1
        guard = ContactGuard(protocol=os.environ.get('SMOLVLA_CONTACT_GUARD_PROTOCOL','legacy'), volume_measure=env.volume_measure)
        guard_enabled = False; validity_enabled = False; limit_reason = None
        volume_splits = env.volume_splits()
        tetra_splits = np.cumsum([len(a['elements']) for a in env._assets])[:-1]
        def volume_minima():
            return [float(x.min()) for x in np.split(env._volume_ratios(), volume_splits)]
        def tetra_minima():
            # Legacy collision-tetrahedra J, diagnostic only when measure is trilinear.
            if env.volume_measure == 'tetra': return volume_minima()
            return [float(x.min()) for x in np.split(env._tetra_volume_ratios(), tetra_splits)]
        def table_loads():
            pads = {'left_pad':0.,'right_pad':0.}; finger = 0; force = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]
                if table not in list(c.geom): continue
                if fingers & set(int(g) for g in c.geom): finger += 1
                for name in pads:
                    if flex[name] in list(c.flex):
                        mujoco.mj_contactForce(m,d,i,force); pads[name] += abs(float(force[0]))
            return pads, finger
        def points(name):
            fid = flex[name]; adr = m.flex_vertadr[fid]
            return d.flexvert_xpos[adr:adr+m.flex_vertnum[fid]]
        def metrics():
            p = points('banana'); center = p.mean(axis=0)
            normal = d.geom_xmat[table].reshape(3,3)[:,2]
            clearance = float(np.min((p-d.geom_xpos[table])@normal)-m.geom_size[table,2])
            forces = {'left_pad':0.,'right_pad':0.}
            contacts = {'left_pad':0,'right_pad':0}
            force = np.zeros(6)
            table_contacts = 0
            for i in range(d.ncon):
                c = d.contact[i]; fids = list(c.flex)
                if flex['banana'] not in fids: continue
                if table in list(c.geom): table_contacts += 1
                for name in forces:
                    if flex[name] in fids:
                        mujoco.mj_contactForce(m,d,i,force)
                        forces[name] += abs(float(force[0])); contacts[name] += 1
            pad_table, finger_table = table_loads()
            return dict(flex_min_volume_ratios=volume_minima(), contact_guard_active=guard.active,
                        contact_guard_protocol=guard.protocol,
                        volume_measure=env.volume_measure, gravity_compensation=env.gravity_compensation, wrist_camera_convention=env.wrist_camera_convention, tetra_min_volume_ratios=tetra_minima(),
                        pad_table_normal_force_n=pad_table, finger_table_contacts=finger_table,
                        sim_time=float(d.time), state=scene.state().tolist(),
                        arm_qdot=d.qvel[arm_dofs].tolist(), banana_center=center.tolist(),
                        banana_bottom_clearance_m=clearance,
                        banana_minus_pad_midpoint_world=(center-(points('left_pad').mean(0)+points('right_pad').mean(0))/2).tolist(),
                        pad_banana_normal_force_abs_sum_n=forces,pad_banana_contacts=contacts,
                        banana_table_contacts=table_contacts, rejected_substeps=int(env.rejected_substeps))
        conn.send(dict(ok=True,versions=versions(),pid=os.getpid(),timestep=float(m.opt.timestep),
                       steps_per_policy=env.steps_per_policy,flex_ids=flex,layout=env.layout_metadata,
                       mujoco_library_sha256=digest(Path(mujoco.__file__).parent/f'libmujoco.so.{mujoco.__version__}'),
                       physics_config=env._replay_config, model_volume_limits=limits, contact_guard_protocol=guard.protocol))
        while True:
            req = conn.recv(timeout=180); command=req['command']; rid=req['request_id']
            t=time.perf_counter()
            if command=='close':
                conn.send(dict(ok=True,request_id=rid)); break
            if command=='reset':
                if trajectory:
                    trajectory.close();retention.register(list(output.glob(trajectory_path.name+'*')))
                episode=req['episode'];trajectory_path=output/f'episode_{episode:02d}_physics.jsonl'
                trajectory=RotatingJsonl(trajectory_path)
                guard.reset(); guard_enabled=bool(req.get('contact_guard',False))
                validity_enabled=bool(req.get('model_validity_limits',False)); limit_reason=None
                env.validity_check=(lambda ratios: model_limit_reason([float(x.min()) for x in np.split(ratios,volume_splits)],limits)) if validity_enabled else None
                state=scene.reset(seed=0)
                reply=dict(state=state,metrics=metrics(),reset_s=time.perf_counter()-t)
            elif command=='observe':
                wrist,external=scene.rgb_pair()
                reply=dict(wrist=wrist,external=external,state=scene.state(),render_s=time.perf_counter()-t)
            elif command=='step':
                if req['episode']!=episode: raise ValueError('cross-episode request')
                if limit_reason: raise RuntimeError('model validity episode ended; reset required')
                ensure_disk_space(output,required_bytes=8*1024**2)
                before=float(d.time); rows=[]; physical=[]; diagnostic=[]
                for raw in req['actions']:
                    action=np.asarray(raw,np.float32).copy()
                    action[6]=np.clip(action[6],0.,1.)
                    guard_info = dict(active=False, intervened=False)
                    if guard_enabled:
                        action,guard_info=guard.apply(action,float(scene.state()[6]),volume_minima())
                    tick=time.perf_counter(); scene.step(action); physical.append(time.perf_counter()-tick)
                    tick=time.perf_counter(); row=metrics()
                    limit_reason=env.model_limit if validity_enabled else None
                    row.update(contact_guard=guard_info,raw_action=np.asarray(raw).tolist(),command_action=action.tolist(),
                        model_limit=limit_reason,
                        applied_ctrl=np.r_[d.ctrl[env.arm_actuator_ids],d.ctrl[env.gripper_actuator_id]/255.].tolist(),
                        transition=req['transition'])
                    trajectory.write(json.dumps(row,allow_nan=False)+'\n')
                    rows.append(row); diagnostic.append(time.perf_counter()-tick)
                    if limit_reason: break
                trajectory.flush()
                if limit_reason:
                    elapsed=float(d.time)-before
                    if not (len(rows)-1)*.01 < elapsed <= len(rows)*.01+1e-7: raise RuntimeError('terminal physics clock drift')
                else: require_transition_dt(before,float(d.time))
                reply=dict(metrics=rows[-1],bridge_step_s=physical,diagnostics_s=diagnostic,
                           model_limit=limit_reason,
                           worker_step_s=time.perf_counter()-t)
                if req.get('include_rows',False): reply['rows']=rows
            else: raise ValueError(command)
            conn.send(dict(ok=True,request_id=rid,episode=episode,**reply))
    except BaseException as exc:
        error=traceback.format_exc()
        try: conn.send(dict(ok=False,error=error,request_id=(req or {}).get('request_id'),worker_kind='infrastructure' if isinstance(exc,InfrastructureError) else 'storage' if isinstance(exc,StorageBudgetError) or isinstance(exc,OSError) and exc.errno in (28,122) else 'physics' if isinstance(exc,RuntimeError) and ('soft scene' in str(exc) or 'compression response' in str(exc)) else 'application'),timeout=2)
        except (BrokenPipeError,OSError,InfrastructureError): pass
        try:(output/'simulation_failure.txt').write_text(error)
        except OSError:pass
        raise
    finally:
        if trajectory: trajectory.close()
        if scene: scene.close()
        conn.close()


def benchmark(a):
    from rl_probe.resources import ResourceMonitor, stats
    from smolvla_edge_deploy.edge.runtime import SmolVLARuntime
    from smolvla_edge_deploy.edge.inference_worker import FixedDiffusionNoise
    from PIL import Image
    out=a.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    monitor=ResourceMonitor(out); monitor.start()
    child=None; conn=None; log=None
    report=dict(status='running',scope='synchronous zero residual, fixed layout repeats; no PPO or reward update',
                episodes=[],phases={},model=str(a.models),seed=a.seed,
                rates=dict(bridge_hz=100,model_hz=50,inference_hz=2,transition_hz=20),
                resource_sample_interval_s=.5,argv=sys.argv)
    started=time.perf_counter()
    try:
        monitor.phase='idle'; time.sleep(1.1)
        manifest=dict(host=platform.uname()._asdict(),policy_runtime=versions(),
                      library_path=os.environ.get('LD_LIBRARY_PATH',''),
                      commands={},sources={},model_hashes={},cache_before=[])
        for name,cmd in [('gpu',['nvidia-smi']),('cpu',['lscpu']),('memory',['free','-b'])]:
            manifest['commands'][name]=subprocess.run(cmd,capture_output=True,text=True,check=True).stdout
        for p in [Path(__file__),ROOT/'scripts/rl_probe/contracts.py',ROOT/'scripts/rl_probe/resources.py',
                  ROOT/'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/softbody_environment.py',
                  ROOT/'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge/scene.py',
                  ROOT.parent/'gello_teleop/smolvla_edge_deploy/edge/runtime.py',
                  ROOT.parent/'gello_teleop/smolvla_edge_deploy/edge/scheduler.py']:
            manifest['sources'][str(p)]=digest(p)
        monitor.phase='hash_check'
        cfg=json.loads((a.models/'deploy_config.json').read_text()); manifest['deploy_config']=cfg
        for name,expected in cfg['sha256'].items():
            actual=digest(a.models/name); manifest['model_hashes'][name]=dict(actual=actual,expected=expected,match=actual==expected)
            if actual!=expected: raise RuntimeError('model hash mismatch: '+name)
        cache=a.models/'engines/ort_trt_fp32'
        manifest['cache_before']=[dict(name=p.name,bytes=p.stat().st_size,mtime=p.stat().st_mtime) for p in cache.glob('*') if p.is_file()]
        write_json(out/'manifest.json',manifest)
        monitor.phase='model_load'; t=time.perf_counter()
        runtime=SmolVLARuntime(a.models,provider='trt',engines_dir=cache,trt_fp16=False)
        runtime.require_provider('TensorrtExecutionProvider')
        report['phases']['model_load_s']=time.perf_counter()-t
        report['providers']=[runtime.sess_g1.get_providers(),runtime.sess_g2.get_providers()]
        if not runtime.rtc_support().get('model_rtc'): raise RuntimeError('RTC model required')
        monitor.phase='warmup_selftest'; t=time.perf_counter()
        report['self_test_passed']=bool(runtime.self_test())
        report['phases']['warmup_selftest_s']=time.perf_counter()-t
        if not report['self_test_passed']: raise RuntimeError('model reference self-test failed')
        monitor.phase='reference_inference'; times=[]
        for _ in range(10):
            t=time.perf_counter()
            _,chunk=runtime.compute_action_chunk_full(runtime.ref['img1_ref'],runtime.ref['img2_ref'],runtime.ref['state_ref'],noise=runtime.ref['noise_ref'])
            times.append(time.perf_counter()-t)
        ref=runtime.ref['ref_chunk'][0,:,:7]*runtime.action_std+runtime.action_mean
        report['reference_inference_s']=stats(times)
        report['reference_inference_raw_s']=times
        report['self_test_max_abs_error']=float(np.max(np.abs(chunk-ref)))
        write_json(out/'summary.json',report)
        monitor.phase='simulation_start'; t=time.perf_counter()
        raw_conn,other=Pipe(duplex=True);conn=DeadlineConnection(raw_conn)
        log=RotatingPipeLog(out/'simulation.log')
        child=subprocess.Popen([str(ROOT/'.venv-mujoco313/bin/python'),str(Path(__file__).resolve()),
            '--child-fd',str(other.fileno()),'--output',str(out)],pass_fds=(other.fileno(),),
            env={**os.environ,'MUJOCO_GL':'egl','SMOLVLA_PARENT_PID':str(os.getpid()),'SMOLVLA_SOFTBODY_FAILURE_DIR':str(out/'physics_failures')},stdout=log,stderr=subprocess.STDOUT,cwd=str(out))
        other.close();log.seal()
        def receive():
            r=conn.recv(timeout=90)
            if not r['ok']: raise RuntimeError(r['error'])
            return r
        hello=receive(); manifest['simulation']=hello; write_json(out/'manifest.json',manifest)
        report['phases']['simulation_start_s']=time.perf_counter()-t
        request_id=0
        def request(command,**kwargs):
            nonlocal request_id
            request_id+=1; r=conn.request(dict(command=command,request_id=request_id,**kwargs),timeout=90)
            if not r['ok']:raise RuntimeError(r['error'])
            if r['request_id']!=request_id: raise RuntimeError('request id mismatch')
            return r
        for ep in range(a.episodes):
            monitor.phase='reset'; t=time.perf_counter(); reset=request('reset',episode=ep)
            reset_s=time.perf_counter()-t
            monitor.phase='render_warmup'; t=time.perf_counter()
            request('observe')  # discard first-use renderer transient before policy input
            render_warmup_s=time.perf_counter()-t
            write_json(out/f'episode_{ep:02d}_initial.json',reset['metrics'])
            # Fixed noise restarts each repeat: these are deterministic layout repeats, not independent test scenes.
            noise=FixedDiffusionNoise(a.seed,50,32); prev=None; prev_ns=None; chunk=None; observed_ns=None
            origin=reset['metrics']['sim_time']; rows=[]; infer_rows=[]; physical=[]; renders=[]; diagnostics=[]
            images=out/f'episode_{ep:02d}_images'; images.mkdir()
            ep_start=time.perf_counter(); monitor.phase='rollout'
            with (out/f'episode_{ep:02d}_transitions.jsonl').open('w') as f:
                for k in range(a.transitions):
                    tick=time.perf_counter(); now_ns=k*50_000_000
                    inference_s=0.; render_s=0.; save_s=0.
                    if k%10==0:
                        obs=request('observe')
                        render_s=obs['render_s']; renders.append(render_s)
                        t=time.perf_counter()
                        prev,chunk=runtime.compute_action_chunk_full(obs['wrist'],obs['external'],obs['state'],
                            noise=noise.for_inference(),prev_chunk_left_over=rtc_leftover(prev,prev_ns,now_ns),inference_delay=0)
                        inference_s=time.perf_counter()-t; prev_ns=now_ns; observed_ns=now_ns
                        infer_rows.append(dict(transition=k,sim_relative_s=k*.05,inference_s=inference_s,render_s=render_s))
                        t=time.perf_counter()
                        Image.fromarray(np.concatenate([obs['wrist'],obs['external']],axis=1)).save(images/f'{k//10:05d}.jpg',quality=90)
                        np.savez_compressed(images/f'{k//10:05d}_policy.npz',state=obs['state'],chunk=chunk,normalized=prev)
                        save_s=time.perf_counter()-t
                    actions=schedule_actions(chunk,observed_ns,now_ns)
                    t=time.perf_counter(); result=request('step',episode=ep,transition=k,actions=actions); rpc_s=time.perf_counter()-t
                    physical.extend(result['bridge_step_s']); diagnostics.extend(result['diagnostics_s'])
                    if abs(result['metrics']['sim_time']-origin-(k+1)*.05)>1e-7: raise RuntimeError('episode clock drift')
                    row=dict(episode=ep,transition=k,sim_relative_s=(k+1)*.05,
                        wall_transition_s=time.perf_counter()-tick,inference_s=inference_s,render_s=render_s,
                        artifact_save_s=save_s,step_rpc_s=rpc_s,worker_step_s=result['worker_step_s'],metrics=result['metrics'])
                    rows.append(row); f.write(json.dumps(row,allow_nan=False)+'\n'); f.flush()
                    if (k+1)%100==0: print(f'episode={ep} transitions={k+1}/{a.transitions} elapsed={time.perf_counter()-ep_start:.1f}s',flush=True)
            wall=time.perf_counter()-ep_start
            entry=dict(episode=ep,transitions=len(rows),bridge_steps=len(physical),sim_seconds=len(rows)*.05,
                rollout_wall_s=wall,reset_wall_s=reset_s,render_warmup_wall_s=render_warmup_s,transitions_per_wall_s=len(rows)/wall,
                bridge_steps_per_wall_s=len(physical)/wall,simulation_realtime_factor=len(rows)*.05/wall,
                bridge_step_s=stats(physical),diagnostics_s=stats(diagnostics),render_s=stats(renders),
                actual_inference_s=stats([x['inference_s'] for x in infer_rows]),transition_wall_s=stats([x['wall_transition_s'] for x in rows]),
                min_clearance_m=min(x['metrics']['banana_bottom_clearance_m'] for x in rows),
                max_clearance_m=max(x['metrics']['banana_bottom_clearance_m'] for x in rows),
                max_rejected_substeps=max(x['metrics']['rejected_substeps'] for x in rows))
            report['episodes'].append(entry); write_json(out/f'episode_{ep:02d}_inference.json',infer_rows)
            write_json(out/'summary.json',report); print(json.dumps(entry),flush=True)
        report['status']='completed'
        request('close'); child.wait(timeout=15)
        if child.returncode!=0: raise RuntimeError('simulation child failed on close')
    except BaseException:
        report['status']='failed'; report['error']=traceback.format_exc()
        (out/'failure.txt').write_text(report['error']); raise
    finally:
        monitor.phase='cleanup'
        if child is not None and child.poll() is None:
            child.terminate()
            try: child.wait(timeout=15)
            except subprocess.TimeoutExpired: child.kill(); child.wait(timeout=5)
        if conn: conn.close()
        if log: log.close()
        report['total_wall_s']=time.perf_counter()-started
        report['resources']=monitor.close()
        write_json(out/'summary.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,default=DEFAULT_MODEL)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--transitions',type=int,default=600)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--child-fd',type=int)
    args=p.parse_args()
    if args.child_fd is not None: simulation(args.child_fd,args.output)
    else:
        if args.episodes<1 or args.transitions<1: p.error('positive episodes/transitions required')
        benchmark(args)
