"""Catch wrong ratio direction, episode padding leakage and reward timing."""
import importlib
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'rl'))

class FineTuneObjectives(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'rl/banana_finetune/objectives.py').exists(), 'Fine-tune objectives missing')
        self.m = importlib.import_module('banana_finetune.objectives')

    def test_bc_excludes_padded_time_and_nonphysical_dimensions(self):
        errors = torch.ones(1,50,32)
        errors[:,2:,:] = 999
        errors[:,:,:7] *= 4
        valid = torch.zeros(1,50,dtype=torch.bool);valid[:,:2]=True
        self.assertEqual(self.m.cfm_mean(errors,valid,7).item(), 4.)
        with self.assertRaises(ValueError): self.m.cfm_mean(errors,torch.zeros_like(valid),7)

    def test_positive_advantage_decreases_flow_error_negative_increases(self):
        current = torch.tensor([2.,2.],requires_grad=True)
        loss, diag = self.m.fpo_loss(current,torch.tensor([2.,2.]),torch.tensor([1.,-1.]),.2)
        loss.backward()
        torch.testing.assert_close(current.grad,torch.tensor([.5,-.5]))
        torch.testing.assert_close(diag['ratio'],torch.ones(2))

    def test_accumulated_bc_matches_padded_batch_loss_and_gradient(self):
        # Uniform microbatch weights overemphasize the seven-step tail case.
        self.assertTrue(hasattr(self.m,'bc_accumulation_weights'),'valid-step accumulation missing')
        valid=torch.arange(50)[None,:]<torch.tensor([7,50,50,50])[:,None]
        weights=self.m.bc_accumulation_weights(~valid)
        torch.testing.assert_close(weights,torch.tensor([7/157,50/157,50/157,50/157],dtype=torch.float64))
        parameter=torch.tensor(2.,dtype=torch.float64,requires_grad=True)
        targets=torch.tensor([1.,3.,4.,5.],dtype=torch.float64)[:,None,None]
        errors=(parameter-targets).square().expand(4,50,32)
        errors=errors+torch.where(valid[:,:,None],0.,999.)
        losses=self.m.cfm_mean(errors,valid,7)
        accumulated=sum(losses[i]*weights[i] for i in range(4))
        # Original loss: (7*1 + 50*1 + 50*4 + 50*9) / 157.
        self.assertAlmostEqual(accumulated.item(),707/157)
        accumulated.backward();self.assertAlmostEqual(parameter.grad.item(),-586/157)

    def test_unpadded_accumulation_preserves_equal_microbatch_weights(self):
        self.assertTrue(hasattr(self.m,'bc_accumulation_weights'),'valid-step accumulation missing')
        torch.testing.assert_close(self.m.bc_accumulation_weights(torch.zeros(4,50,dtype=torch.bool)),
                                   torch.full((4,),.25,dtype=torch.float64))

    def test_accumulation_rejects_an_empty_or_nonboolean_sample(self):
        self.assertTrue(hasattr(self.m,'bc_accumulation_weights'),'valid-step accumulation missing')
        for padding in [torch.ones(4,50,dtype=torch.bool),torch.zeros(4,50),torch.zeros(0,50,dtype=torch.bool)]:
            with self.subTest(shape=padding.shape,dtype=padding.dtype),self.assertRaises(ValueError):
                self.m.bc_accumulation_weights(padding)

    def test_clip_stops_further_reinforcement_of_positive_advantage(self):
        current=torch.tensor([1.],requires_grad=True)
        loss,diag=self.m.fpo_loss(current,torch.tensor([2.]),torch.tensor([1.]),.2)
        self.assertAlmostEqual(loss.item(),-1.2,places=6)
        loss.backward();self.assertEqual(current.grad.item(),0.)

    def test_mc_return_uses_actual_decision_duration(self):
        actual=self.m.mc_returns([1.,2.,3.],[2,1,4],.5)
        np.testing.assert_allclose(actual,[1.875,3.5,3.])

    def test_loo_baseline_excludes_own_episode(self):
        actual=self.m.loo_advantages([[1.,2.],[3.,4.],[5.]], normalize=False)
        np.testing.assert_allclose(actual[0],[-3.,-2.]);np.testing.assert_allclose(actual[1],[0.,2.]);np.testing.assert_allclose(actual[2],[3.])

    def test_model_limit_overrides_success_reward(self):
        actual=self.m.transition_reward(0.,10.,success=True,drop=False,model_limit=True,gamma=.99)
        self.assertEqual(actual,-5.)

    def test_nonfinite_proxy_rejected(self):
        with self.assertRaises(ValueError):
            self.m.fpo_loss(torch.tensor([float('nan')]),torch.zeros(1),torch.ones(1),.2)

if __name__=='__main__': unittest.main()
