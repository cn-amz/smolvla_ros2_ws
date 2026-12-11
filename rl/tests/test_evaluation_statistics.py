"""Evaluation uncertainty must not hide missing or failed cases."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('stat_evaluator', ROOT / 'scripts/evaluate_residual_ppo.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


class EvaluationStatisticsTests(unittest.TestCase):
    def test_no_data_has_no_invented_interval(self):
        result = evaluator.summarize([], 50)
        self.assertIsNone(result['original']['success_rate_ci95'])
        self.assertIsNone(result['original']['success_rate_attempted'])
        self.assertEqual(result['original']['valid_completion_fraction'], 0.)
        self.assertEqual(result['paired']['unattempted_pairs'], 50)

    def test_zero_success_still_has_nonzero_uncertainty(self):
        rows = [dict(base_seed=s, method='original', outcome='timeout') for s in range(50)]
        result = evaluator.summarize(rows, 50, methods=('original',))
        lower, upper = result['original']['success_rate_ci95']
        self.assertAlmostEqual(lower, 0., places=12)
        self.assertAlmostEqual(upper, .0713475991, places=8)
        self.assertFalse(result['paired']['enabled'])

    def test_errors_are_excluded_but_attempted_rate_is_visible(self):
        rows = [dict(base_seed=0, method='original', outcome='success'),
                dict(base_seed=1, method='original', outcome='infrastructure_error')]
        result = evaluator.summarize(rows, 4)
        method = result['original']
        self.assertEqual(method['success_rate'], 1.)
        self.assertEqual(method['success_rate_attempted'], .5)
        self.assertEqual(method['valid_completion_fraction'], .25)
        self.assertEqual(method['attempted_fraction'], .5)
        self.assertEqual(result['paired']['pairs_with_errors'], 1)
        self.assertEqual(result['paired']['incomplete_attempted_pairs'], 2)

    def test_paired_difference_uses_only_complete_valid_pairs(self):
        rows = [dict(base_seed=s, method=m, outcome='success' if m == 'reinforced' else 'timeout')
                for s in range(6) for m in ('original', 'reinforced')]
        rows += [dict(base_seed=6, method='original', outcome='physics_error'),
                 dict(base_seed=6, method='reinforced', outcome='success')]
        result = evaluator.summarize(rows, 8)['paired']
        self.assertEqual(result['completed'], 6)
        self.assertEqual(result['success_rate_difference'], 1.)
        self.assertAlmostEqual(result['mcnemar_exact_p_two_sided'], .03125)
        self.assertEqual(result['pairs_with_errors'], 1)
        self.assertEqual(result['missing_valid_pairs'], 2)
        self.assertEqual(result['unattempted_pairs'], 1)

    def test_duplicate_case_cannot_inflate_effective_sample_size(self):
        row = dict(base_seed=1, method='original', outcome='success')
        with self.assertRaises(ValueError):
            evaluator.summarize([row, row], 2)


if __name__ == '__main__':
    unittest.main()
