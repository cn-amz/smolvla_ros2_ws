"""Full robot approach/close/lift/hold/release; no policy or fruit attachment.

This checks physics survival separately from whether the open-loop grasp holds.
The endpoint comes from the recorded failing policy action; it is not an exact
replay of the entire wall-clock-driven policy session.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import mujoco
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src/smolvla_mujoco_bridge'), str(ROOT.parent/'gello_teleop')]
from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment
from smolvla_mujoco_bridge.softbody_mesh import signed_volumes


def probe(legacy=False, barrier=True):
    with np.load(ROOT/'docs/softbody-policy-inversion-20260918.npz') as f:
        config=json.loads(str(f['metadata']))['config'];target=f['action'].copy()
    env=SoftBodyEnvironment(**config, pad_internal_contact_filter=not legacy, pad_compression_barrier=barrier)
    m,d=env.model,env.data
    minima=np.ones(3); completed=0; stages=[]; durations=[]
    check=env._check
    def checked(before):
        nonlocal completed
        check(before);completed+=1
        for j,(fid,asset) in enumerate(zip(env._flex_ids,env._assets)):
            adr=m.flex_vertadr[fid]
            ratios=signed_volumes(d.flexvert_xpos[adr:adr+len(asset['points'])],asset['elements'])/signed_volumes(asset['points'],asset['elements'])
            minima[j]=min(minima[j],ratios.min())
    env._check=checked
    def banana():
        fid=env._flex_ids[0];adr=m.flex_vertadr[fid]
        p=d.flexvert_xpos[adr:adr+m.flex_vertnum[fid]]
        return dict(center=p.mean(0).tolist(), bottom=float(p[:,2].min()))
    def stage(name,start,end,steps):
        for k in range(steps):
            f=(k+1)/steps;f=f*f*(3-2*f)
            t=time.perf_counter();env.step(start+f*(end-start));durations.append((time.perf_counter()-t)*1000)
        ratios=[]
        for fid,asset in zip(env._flex_ids[1:],env._assets[1:]):
            adr=m.flex_vertadr[fid]
            ratios.append(float(np.min(signed_volumes(d.flexvert_xpos[adr:adr+len(asset['points'])],asset['elements'])/signed_volumes(asset['points'],asset['elements']))))
        stages.append(dict(name=name,time=float(d.time),banana=banana(),gripper=float(env.get_smolvla_state()[6]),pad_min_volume_ratios=ratios))
    try:
        initial=env.reset()[0];rest=banana()
        approach=np.r_[target[:6],0.]
        stage('approach',initial,approach,400)
        stage('close',approach,target,100)
        stage('prelift_hold',target,target,200)
        # IK for 50 mm upward movement at the current tool orientation.
        sid=m.site('ag95_pinch').id;goal=d.site_xpos[sid].copy()+[0,0,.05]
        rotation=d.site_xmat[sid].reshape(3,3).copy()
        ik=mujoco.MjData(m);ik.qpos[:]=d.qpos;q=d.qpos[env.arm_qpos_addrs].copy()
        for _ in range(300):
            ik.qpos[env.arm_qpos_addrs]=q;mujoco.mj_kinematics(m,ik);mujoco.mj_comPos(m,ik)
            current=ik.site_xmat[sid].reshape(3,3)
            error=np.r_[goal-ik.site_xpos[sid],.1*.5*np.cross(current.T,rotation.T).sum(0)]
            if np.linalg.norm(error)<1e-5:break
            jp=np.zeros((3,m.nv));jr=jp.copy();mujoco.mj_jacSite(m,ik,jp,jr,sid)
            jac=np.vstack((jp,.1*jr))[:,m.jnt_dofadr[env.arm_joint_ids]]
            q+=np.clip(jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*1e-5,error),-.1,.1)
        else:raise RuntimeError('lift IK did not converge')
        lifted=np.r_[q,target[6]]
        stage('lift',target,lifted,200)
        stage('hold',lifted,lifted,200)
        opened=lifted.copy();opened[6]=0
        stage('release',lifted,opened,100)
        stage('settle',opened,opened,100)
        return dict(physics_passed=True,legacy_mount_contacts=legacy,compression_barrier=barrier,completed_substeps=completed,
                    min_volume_ratios=minima.tolist(),step_ms_p50_p95=np.percentile(durations,[50,95]).tolist(),
                    initial_banana=rest,stages=stages,
                    held_clear_of_table=stages[-3]['banana']['bottom']>.625,
                    note='Open-loop grasp outcome is separate from physics survival.')
    except RuntimeError as error:
        return dict(physics_passed=False,legacy_mount_contacts=legacy,compression_barrier=barrier,completed_substeps=completed,
                    min_volume_ratios=minima.tolist(),failure=str(error),stages=stages)
    finally:env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-mount-contacts',action='store_true')
    parser.add_argument('--no-compression-barrier',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=probe(args.legacy_mount_contacts, not args.no_compression_barrier)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['physics_passed'] else 2)
