import unittest
import numpy as np
from smolvla_mujoco_bridge.softbody_compression import compression_energy_forces

class CompressionTests(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[0.,0,0],[.01,0,0],[0,.02,0],[0,0,.03]])
        self.e=np.array([[0,1,2,3]]);self.v=np.array([1e-6])
    def test_small_strain_unchanged_and_inversion_rejected(self):
        energy,force,_=compression_energy_forces(self.p,self.e,self.v,5e5)
        self.assertEqual(energy,0);np.testing.assert_array_equal(force,0)
        p=self.p.copy();p[:,2]*=-1
        with self.assertRaisesRegex(RuntimeError,'nonpositive'):
            compression_energy_forces(p,self.e,self.v,5e5)
    def test_force_is_conservative_and_internally_balanced(self):
        p=self.p.copy();p[:,2]*=.3
        energy,force,_=compression_energy_forces(p,self.e,self.v,5e5)
        self.assertGreater(energy,0)
        np.testing.assert_allclose(force.sum(0),0,atol=1e-10)
        np.testing.assert_allclose(np.cross(p,force).sum(0),0,atol=1e-10)
        for i in range(4):
            for j in range(3):
                plus=p.copy();minus=p.copy();plus[i,j]+=1e-8;minus[i,j]-=1e-8
                ep=compression_energy_forces(plus,self.e,self.v,5e5)[0]
                em=compression_energy_forces(minus,self.e,self.v,5e5)[0]
                self.assertAlmostEqual(force[i,j],-(ep-em)/2e-8,delta=1e-5)
