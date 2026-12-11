"""Run explicitly with patched .venv-mujoco313; no GPU model is loaded."""
import os
from pathlib import Path
from multiprocessing import Pipe
import subprocess
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[2]

class SimulationIntegration(unittest.TestCase):
    def test_real_softbody_reset_render_and_five_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            conn,other=Pipe()
            with open(Path(folder)/'child.log','w') as log:
                child=subprocess.Popen([sys.executable,str(ROOT/'scripts/rl_baseline.py'),
                    '--child-fd',str(other.fileno()),'--output',folder],
                    pass_fds=(other.fileno(),),env={**os.environ,'MUJOCO_GL':'egl'},stdout=log,stderr=subprocess.STDOUT)
                other.close()
                def recv():
                    self.assertTrue(conn.poll(60),'simulation timeout')
                    r=conn.recv(); self.assertTrue(r['ok'],r.get('error')); return r
                def send(command,rid,**kw):
                    conn.send(dict(command=command,request_id=rid,**kw)); r=recv()
                    self.assertEqual(r['request_id'],rid); return r
                try:
                    hello=recv(); self.assertEqual(len(set(hello['flex_ids'].values())),3)
                    reset=send('reset',1,episode=0)
                    send('observe',20)  # discard the renderer's first frame
                    obs=send('observe',2)
                    self.assertEqual(obs['wrist'].shape,(480,640,3))
                    self.assertEqual(obs['external'].dtype,np.uint8)
                    step=send('step',3,episode=0,transition=0,actions=np.tile(reset['state'],(5,1)),include_rows=True)
                    self.assertAlmostEqual(step['metrics']['sim_time']-reset['metrics']['sim_time'],.05,places=8)
                    self.assertEqual(len(step['bridge_step_s']),5)
                    self.assertTrue(np.isfinite(step['metrics']['banana_bottom_clearance_m']))
                    self.assertEqual(len(step['metrics']['flex_min_volume_ratios']),3)
                    self.assertTrue(all(x>0 for x in step['metrics']['flex_min_volume_ratios']))
                    self.assertFalse(any(r['contact_guard']['intervened'] for r in step['rows']))
                    again=send('reset',4,episode=1,contact_guard=True)
                    np.testing.assert_allclose(again['state'],reset['state'],atol=1e-6)
                    fresh=send('observe',21)
                    np.testing.assert_array_equal(obs['wrist'],fresh['wrist'])
                    np.testing.assert_array_equal(obs['external'],fresh['external'])
                    guarded=send('step',22,episode=1,transition=0,actions=np.tile(again['state'],(5,1)),include_rows=True)
                    self.assertFalse(any(r['contact_guard']['intervened'] for r in guarded['rows']))
                    np.testing.assert_array_equal(guarded['metrics']['state'],step['metrics']['state'])
                    send('close',5); child.wait(timeout=10); self.assertEqual(child.returncode,0)
                finally:
                    if child.poll() is None: child.terminate(); child.wait(timeout=10)
                    conn.close()

if __name__=='__main__': unittest.main()
