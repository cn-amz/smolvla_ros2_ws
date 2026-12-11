"""Offline sensitivity test, no changes to installed/default model or policy.
Banana E is an elastic surrogate of the paper's instantaneous Burgers modulus,
NOT a fit of its creep model. Pad/friction/actuator remain unchanged: public data
do not identify their actual material or transmission. Use cases sequentially.
"""
import argparse,copy,json
from pathlib import Path
from unittest.mock import patch
from probe_softbody_robot_grasp import probe,ROOT
from smolvla_mujoco_bridge.softbody_model import load_materials
CASES={'baseline':50000.,'ripe_raja':505000.,'ripe_kepok':611000.,'green_ambon':1402000.}
SOURCE='https://agriculturejournals.cz/pdfs/rae/2025/03/05.pdf'
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=CASES,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    materials=load_materials();materials['banana']['young']=CASES[a.case]
    with patch('smolvla_mujoco_bridge.softbody_scene_model.load_materials',side_effect=lambda:copy.deepcopy(materials)),patch('smolvla_mujoco_bridge.softbody_environment.load_materials',side_effect=lambda:copy.deepcopy(materials)):
        result=probe()
    result.update(case=a.case,materials=materials,source=SOURCE,assumption='Homogeneous elastic surrogate using table 1 instantaneous E0 only; 3 cm unpeeled specimen, 34.3 N/600 s creep experiment, not a whole-fruit calibrated model. Pad/contact friction/actuator not calibrated.',default_modified=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
