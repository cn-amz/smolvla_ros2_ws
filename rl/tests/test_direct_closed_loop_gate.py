"""Actual result records must not turn divergence or incomplete runs into passes."""
import importlib
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'rl')]


class ClosedLoopGateTests(unittest.TestCase):
    def setUp(self):
        module = importlib.import_module('verify_direct_closed_loop')
        self.assertTrue(callable(getattr(module, 'closed_loop_gate', None)),
                        'Complete paired outcomes need an explicit validation gate')
        self.gate = module.closed_loop_gate
        self.rows = [{'seed': 101, 'method': 'original-trt', 'outcome': 'success',
                      'shadow_max_abs_raw': 1e-6, 'shadow_comparisons': 1},
                     {'seed': 101, 'method': 'original-pytorch', 'outcome': 'success',
                      'shadow_max_abs_raw': 0., 'shadow_comparisons': 0}]

    def test_complete_equal_pair_passes(self):
        self.assertTrue(self.gate(self.rows, [101])['passed'])

    def test_different_pair_outcomes_fail(self):
        self.rows[1]['outcome'] = 'timeout'
        self.assertFalse(self.gate(self.rows, [101])['passed'])

    def test_large_shadow_error_fails(self):
        self.rows[0]['shadow_max_abs_raw'] = .003
        self.assertFalse(self.gate(self.rows, [101])['passed'])

    def test_missing_or_duplicate_cases_fail(self):
        self.assertFalse(self.gate(self.rows[:1], [101])['passed'])
        self.assertFalse(self.gate(self.rows + self.rows[:1], [101])['passed'])

    def test_physics_error_or_missing_shadow_fails(self):
        self.rows[0]['outcome'] = self.rows[1]['outcome'] = 'physics_error'
        self.assertFalse(self.gate(self.rows, [101])['passed'])
        self.rows[0]['outcome'] = self.rows[1]['outcome'] = 'success'
        self.rows[0]['shadow_comparisons'] = 0
        self.assertFalse(self.gate(self.rows, [101])['passed'])


if __name__ == '__main__':
    unittest.main()
