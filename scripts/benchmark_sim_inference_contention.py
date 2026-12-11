"""Controlled TRT/soft-MuJoCo contention test. No ROS commands or hardware.
Run with policy Python; child uses the isolated MuJoCo Python. Keeps runtime code
unchanged. Fixed reference inputs, RTC path, 2 Hz requests; excludes IPC/ROS age.
"""
import argparse,json,os,signal,subprocess,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src/smolvla_mujoco_bridge'),str(ROOT.parent/'gello_teleop')]

def workload(mode,ready,stop,output):
    import numpy as np
    from smolvla_mujoco_bridge.scene import FruitScene
    scene=FruitScene(banana_model='ycb_soft');scene.reset();action=scene.state()
    if 'contact' in mode:
        import mujoco
        saved=np.load(ROOT/'docs/softbody-policy-inversion-second-20260918.npz')
        meta=json.loads(str(saved['metadata']));e=scene._environment
        mujoco.mj_setState(e.model,e.data,saved['before'],meta['state_spec']);mujoco.mj_forward(e.model,e.data)
        action=saved['action'].copy()
    steps=[];renders=[];last=0
    try:
        if mode.startswith('render'):scene.rgb_pair()
        ready.write_text('ready')
        while not stop.exists():
            start=time.perf_counter();scene.step(action);steps.append((time.perf_counter()-start)*1000)
            now=time.perf_counter()
            if mode.startswith('render') and now-last>=1/30:
                t=time.perf_counter();scene.rgb_pair();renders.append((time.perf_counter()-t)*1000);last=now
            time.sleep(max(0,.01-(time.perf_counter()-start)))
    finally:
        scene.close()
        def stats(x):return dict(count=len(x),p50_p95_max_ms=np.percentile(x,[50,95,100]).tolist()) if x else None
        output.write_text(json.dumps(dict(step=stats(steps),render=stats(renders)),indent=2))

def benchmark(args):
    import numpy as np
    from smolvla_edge_deploy.edge.runtime import SmolVLARuntime
    rt=SmolVLARuntime(args.models,provider='trt',engines_dir=args.models/'engines/ort_trt_fp32',trt_fp16=False)
    rt.require_provider('TensorrtExecutionProvider')
    if not rt.self_test():raise RuntimeError('runtime self-test failed')
    def infer():return rt.compute_action_chunk_full(rt.ref['img1_ref'],rt.ref['img2_ref'],rt.ref['state_ref'],noise=rt.ref['noise_ref'])
    reference=infer()[1];report=dict(scope='Fixed reference RTC inference at 2 Hz, HOME or failure-snapshot contact as named in phase, no ROS/viewer/JPEG/IPC; not an end-to-end grasp test',phases=[])
    args.output.mkdir(parents=True,exist_ok=True)
    for phase in args.phases:
        child=None
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);ready=folder/'ready';stop=folder/'stop';metrics=args.output/(phase+'_simulation.json')
            with (args.output/(phase+'.log')).open('w') as log:
                try:
                    if phase in ('physics','render','physics_contact','render_contact'):
                        env=os.environ.copy();env['MUJOCO_GL']='egl'
                        child=subprocess.Popen([str(ROOT/'.venv-mujoco313/bin/python'),__file__,'--workload',phase,'--ready',str(ready),'--stop',str(stop),'--metrics',str(metrics)],env=env,stdout=log,stderr=subprocess.STDOUT)
                        deadline=time.monotonic()+40
                        while not ready.exists():
                            if child.poll() is not None:raise RuntimeError('workload failed: '+(args.output/(phase+'.log')).read_text())
                            if time.monotonic()>deadline:raise RuntimeError('workload startup timeout')
                            time.sleep(.1)
                    times=[];error=0.
                    for _ in range(args.samples):
                        t=time.perf_counter();out=infer()[1];elapsed=time.perf_counter()-t;times.append(elapsed*1000)
                        error=max(error,float(np.max(np.abs(out-reference))))
                        if child is not None and child.poll() is not None:raise RuntimeError('workload died')
                        time.sleep(max(0,.5-elapsed))
                    result=dict(phase=phase,n=len(times),p50_p95_max_ms=np.percentile(times,[50,95,100]).tolist(),raw_ms=times,max_action_difference=error)
                finally:
                    if child is not None:
                        stop.write_text('stop')
                        try:child.wait(timeout=10)
                        except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=10)
                if metrics.exists():result['simulation']=json.loads(metrics.read_text())
                report['phases'].append(result);(args.output/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workload',choices=['physics','render','physics_contact','render_contact']);p.add_argument('--ready',type=Path);p.add_argument('--stop',type=Path);p.add_argument('--metrics',type=Path);p.add_argument('--models',type=Path);p.add_argument('--output',type=Path);p.add_argument('--phases',nargs='+',default=['alone_before','physics','render','alone_after'],choices=['alone_before','physics','render','physics_contact','render_contact','alone_after']);p.add_argument('--samples',type=int,default=16);a=p.parse_args()
    if a.workload:workload(a.workload,a.ready,a.stop,a.metrics)
    else:benchmark(a)
