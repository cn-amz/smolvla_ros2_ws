"""Offline empty-close and blocked-force check against a fixed 40 mm sphere.
This is a simulation fixture, not manufacturer replication or force calibration.
"""
import json,sys,xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch
import mujoco,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src/smolvla_mujoco_bridge'),str(ROOT.parent/'gello_teleop')]
from smolvla_mujoco_bridge.softbody_environment import SoftBodyEnvironment,HOME
from smolvla_mujoco_bridge import softbody_scene_model as builder
CONFIG=dict(scene_xml=ROOT.parent/'gello_teleop/scenes/scene_desktop_fruit_pick_place.xml')
def front(e,fid):
 m,d=e.model,e.data;start=m.flex_nodeadr[fid]
 return np.mean([d.xpos[int(m.flex_nodebodyid[n])]+d.xmat[int(m.flex_nodebodyid[n])].reshape(3,3)@m.flex_node[n] for n in range(start,start+4)],axis=0)
def gap(e):return float(np.linalg.norm(front(e,e._flex_ids[1])-front(e,e._flex_ids[2])))
e=SoftBodyEnvironment(**CONFIG)
try:
 e.reset();center=(front(e,e._flex_ids[1])+front(e,e._flex_ids[2]))/2;opened=gap(e);history=[]
 for i in range(150):e.step(np.r_[HOME,1.]);history.append([float(e.data.time-.5),gap(e)])
 final=history[-1][1];t90=next((t for t,g in history if g<=final+.1*(opened-final)),None)
 result=dict(scope=__doc__,open_pad_front_centroid_gap_m=opened,closed_gap_m=final,empty_close_90percent_time_s=t90,actuator_force_range=e.model.actuator_forcerange[e.gripper_actuator_id].tolist(),source='https://en.dh-robotics.com/product/ag',manufacturer=dict(stroke_mm=95,force_per_jaw_N=[45,160],opening_closing_time_s=.9),default_modified=False)
finally:e.close()
original=builder._robot_tree
def with_fixture(*a,**kw):
 root,pose,meta=original(*a,**kw)
 ET.SubElement(root.find('worldbody'),'geom',name='force_probe_sphere',type='sphere',size='.02',pos=' '.join(map(str,center)),contype='1',conaffinity='1',friction='.8 .005 .0001',rgba='.4 .4 .4 1')
 return root,pose,meta
with patch.object(builder,'_robot_tree',side_effect=with_fixture):e=SoftBodyEnvironment(**CONFIG)
try:
 e.reset();samples=[]
 for i in range(200):
  e.step(np.r_[HOME,1.])
  if i>=150:
   mujoco.mj_forward(e.model,e.data);gid=e.model.geom('force_probe_sphere').id;forces=[0.,0.];metal=0
   for k,c in enumerate(e.data.contact):
    if gid not in c.geom:continue
    f=np.zeros(6);mujoco.mj_contactForce(e.model,e.data,k,f)
    for j,fid in enumerate(e._flex_ids[1:]):
     if fid in c.flex:forces[j]+=float(f[0])
    if np.all(c.flex<0):metal+=1
   samples.append(forces+[metal])
 result['blocked_sphere']=dict(mean_pad_normal_force_N=np.mean(samples,axis=0)[:2].tolist(),max_metal_contacts=max(s[2] for s in samples),valid_for_manufacturer_force_comparison=False,final_gripper=float(e.get_smolvla_state()[6]),note='Sum of contact normal magnitudes per pad, not a calibrated net jaw force; sphere shape differs from manufacturer fixture.')
except RuntimeError as error:result['blocked_sphere']=dict(failure=str(error))
finally:e.close()
p=ROOT/'docs/public-materials-20260919/ag95-spec-probe.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
