"""Catch on-policy draws changing the paired BC demonstration schedule."""
import importlib
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'rl'))

class SamplingContract(unittest.TestCase):
    def test_online_draws_do_not_consume_demo_rng(self):
        self.assertTrue((ROOT/'rl/banana_finetune/sampling.py').exists(),'Separate sampling streams missing')
        m=importlib.import_module('banana_finetune.sampling')
        bc=m.Draws(42);rl=m.Draws(42)
        actual=[]
        for _ in range(4):
            actual.append(rl.demo(10));rl.online(999)
        self.assertEqual(actual,[0,7,6,4])
        self.assertEqual([bc.demo(10) for _ in range(4)],[0,7,6,4])

if __name__=='__main__':unittest.main()
