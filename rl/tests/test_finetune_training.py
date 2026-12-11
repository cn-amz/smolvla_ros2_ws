"""Protect original normalization, episode boundaries and atomic weight validation."""
import importlib
from pathlib import Path
import sys
import unittest
import torch
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'rl'))

class TrainingContract(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'rl/banana_finetune/training.py').exists(),'Training contract missing')
        self.m=importlib.import_module('banana_finetune.training')

    def test_actions_use_original_norm_and_zero_dimension_padding(self):
        raw=torch.full((50,7),5.)
        action,valid=self.m.prepare_actions(raw,torch.full((7,),1.),torch.full((7,),2.),torch.arange(50)>=2)
        torch.testing.assert_close(action[0,:2,:7],torch.full((2,7),2.))
        self.assertFalse(action[0,:,7:].any());self.assertEqual(int(valid.sum()),2)

    def test_overlay_validates_all_keys_before_mutating(self):
        model=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Linear(2,1))
        with torch.no_grad(): model[0].bias.zero_()
        model[0].requires_grad_(False)
        old={k:v.clone() for k,v in model.state_dict().items()}
        bad={'1.weight':torch.ones(1,2)}
        with self.assertRaises(ValueError):self.m.overlay_trainable(model,bad)
        for k,v in model.state_dict().items():torch.testing.assert_close(v,old[k])
        good={'1.weight':torch.ones(1,2),'1.bias':torch.ones(1)}
        self.m.overlay_trainable(model,good)
        torch.testing.assert_close(model(torch.zeros(2)),torch.ones(1))
        torch.testing.assert_close(model[0].weight,old['0.weight'])

    def test_wrong_weight_shape_or_frozen_key_rejected(self):
        model=torch.nn.Linear(2,1)
        with self.assertRaises(ValueError):self.m.overlay_trainable(model,{'weight':torch.ones(2,1),'bias':torch.ones(1)})
        model.weight.requires_grad_(False)
        with self.assertRaises(ValueError):self.m.overlay_trainable(model,{'weight':torch.ones(1,2),'bias':torch.ones(1)})

if __name__=='__main__':unittest.main()
