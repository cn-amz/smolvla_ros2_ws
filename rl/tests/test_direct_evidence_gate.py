"""Verification reports must belong to the weights and code being checked."""
import copy
import importlib
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'rl')]


class EvidenceGateTests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module('verify_direct_checkpoint')
        self.identity = {'checkpoint_sha256': 'same', 'sources_sha256': {'adapter': 'v1'}}
        self.alignment = {'all_passed': True, 'identity': self.identity, 'cases': [{'passed': True}] * 32}
        active = {'parameters': 2, 'requires_grad': 2, 'tensors_with_grad': 1,
                  'all_gradients_finite': True, 'gradient_norm': 1.}
        self.gradient = {'identity': self.identity, 'optimizer_step_performed': False, 'loss': 1.,
                         'groups': {name: copy.deepcopy(active) for name in
                                    ['action_expert', 'state_projection', 'action_projection']}}
        self.gradient['groups']['frozen_vlm'] = {'parameters': 4, 'requires_grad': 0,
                                               'tensors_with_grad': 0, 'gradient_norm': 0.,
                                               'all_gradients_finite': True}

    def test_bound_finite_gradients_pass(self):
        self.assertTrue(self.module.offline_evidence_gate(self.alignment, self.gradient, self.identity))

    def test_changed_checkpoint_or_code_fails(self):
        other = copy.deepcopy(self.identity)
        other['sources_sha256']['adapter'] = 'v2'
        self.assertFalse(self.module.offline_evidence_gate(self.alignment, self.gradient, other))
        self.gradient['identity'] = {'checkpoint_sha256': 'other'}
        self.assertFalse(self.module.offline_evidence_gate(self.alignment, self.gradient, self.identity))

    def test_zero_nonfinite_or_frozen_gradients_fail(self):
        for norm in [0., float('nan'), float('inf')]:
            report = copy.deepcopy(self.gradient)
            report['groups']['action_expert']['gradient_norm'] = norm
            self.assertFalse(self.module.offline_evidence_gate(self.alignment, report, self.identity))
        self.gradient['groups']['frozen_vlm']['tensors_with_grad'] = 1
        self.assertFalse(self.module.offline_evidence_gate(self.alignment, self.gradient, self.identity))

    def test_incomplete_or_updated_reports_fail(self):
        self.gradient['optimizer_step_performed'] = True
        self.assertFalse(self.module.offline_evidence_gate(self.alignment, self.gradient, self.identity))
        self.gradient['optimizer_step_performed'] = False
        self.alignment['cases'] = []
        self.assertFalse(self.module.offline_evidence_gate(self.alignment, self.gradient, self.identity))

    def test_completed_or_partial_evidence_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.module.require_unused_offline_output(path)
            for name in ['alignment.json', 'gradient-check.json', 'alignment-progress.json', 'strict-load.json']:
                record = path / name
                record.write_text('{}')
                with self.assertRaises(FileExistsError):
                    self.module.require_unused_offline_output(path)
                record.unlink()


if __name__ == '__main__':
    unittest.main()
