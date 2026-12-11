"""Input/RTC invariants required before original-network verification."""
import importlib
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'rl'))


class DirectPolicyContract(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / 'rl/banana_direct/pytorch_policy.py').is_file(),
                        'Original checkpoint input adapter is not implemented')
        self.module = importlib.import_module('banana_direct.pytorch_policy')

    def test_feature_correction_keeps_masked_camera(self):
        data = {'input_features': {'observation.state': {'type': 'STATE', 'shape': [6]},
                                  'observation.images.camera3': {'type': 'VISUAL', 'shape': [3, 256, 256]}},
                'output_features': {'action': {'type': 'ACTION', 'shape': [7]}}}
        corrected = self.module.correct_feature_config(data)
        self.assertEqual(corrected['input_features']['observation.state']['shape'], [7])
        self.assertEqual(list(corrected['input_features'])[1:],
                         ['observation.images.camera1', 'observation.images.camera2',
                          'observation.images.empty_camera_0'])
        self.assertEqual(corrected['empty_cameras'], 1)
        self.assertEqual(data['input_features']['observation.state']['shape'], [6])

    def test_frame_uint8_and_float_layouts_match(self):
        image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        a = self.module.frame_array(image)
        b = self.module.frame_array(image.transpose(2, 0, 1)[None].astype(np.float32) / 255)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (1, 3, 2, 4))
        with self.assertRaises(ValueError):
            self.module.frame_array(np.full((1, 3, 2, 4), np.nan, np.float32))

    def test_rtc_no_prefix_and_partial_prefix(self):
        prev, mask = self.module.rtc_arrays(None, inference_delay=0)
        self.assertFalse(prev.any()); self.assertFalse(mask.any())
        prefix = np.arange(25 * 32, dtype=np.float32).reshape(25, 32)
        prev, mask = self.module.rtc_arrays(prefix, inference_delay=5)
        np.testing.assert_array_equal(prev[0, :25], prefix)
        self.assertFalse(prev[0, 25:].any())
        np.testing.assert_array_equal(mask[0, :5], np.ones(5, np.float32))
        np.testing.assert_allclose(mask[0, 5:10], [5/6, 4/6, 3/6, 2/6, 1/6], atol=1e-7)
        self.assertFalse(mask[0, 10:].any())
        with self.assertRaises(ValueError):
            self.module.rtc_arrays(np.zeros((1, 25, 32), np.float32), 0)

    def test_rtc_identity_correction_and_gradients(self):
        x = torch.ones(1, 50, 32, requires_grad=True)
        v = torch.full_like(x, 3.)
        previous = torch.full_like(x, 2.)
        mask = torch.ones(1, 50)
        actual = self.module.rtc_velocity(x, v, torch.tensor([.5]), previous, mask)
        expected = v - 2 * (previous - (x - .5 * v))
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all());self.assertTrue(x.grad.any())
        off = self.module.rtc_velocity(x.detach(), v, torch.tensor([1.]), previous, torch.zeros_like(mask))
        torch.testing.assert_close(off, v)

    def test_denoise_restores_boolean_attention_mask(self):
        captured = {}
        def denoise(**kwargs):
            captured.update(kwargs)
            return torch.zeros_like(kwargs['x_t'])
        runtime = self.module.OriginalSmolVLAPolicy.__new__(self.module.OriginalSmolVLAPolicy)
        runtime.model = SimpleNamespace(denoise_step=denoise)
        x = torch.zeros(1, 50, 32)
        runtime.denoise_step(x, torch.tensor([1.]), [torch.zeros(1), torch.zeros(1)],
                             torch.ones(1, 241), x, torch.zeros(1, 50))
        self.assertEqual(captured['prefix_pad_masks'].dtype, torch.bool)


if __name__ == '__main__':
    unittest.main()
