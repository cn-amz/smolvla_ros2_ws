import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from contracts import schedule_actions, require_transition_dt, rtc_leftover

class Contracts(unittest.TestCase):
    def test_model_points_are_not_played_at_double_speed(self):
        chunk = np.zeros((50, 7), np.float32)
        chunk[:, 0] = np.arange(50)
        chunk[:, 6] = np.arange(50) / 50
        actions = schedule_actions(chunk, 0, 0)
        np.testing.assert_allclose(actions[:, 0], [0, .5, 1, 1.5, 2])
        np.testing.assert_allclose(actions[:, 6], [0, .02, .02, .04, .04])
    def test_rtc_consumes_model_points(self):
        x = np.arange(50 * 32).reshape(50,32)
        np.testing.assert_array_equal(rtc_leftover(x, 0, 500_000_000), x[25:])
        self.assertIsNone(rtc_leftover(None, None, 0))
    def test_transition_time_must_be_exact(self):
        require_transition_dt(0.5, .55)
        with self.assertRaises(ValueError): require_transition_dt(.5, .525)
    def test_nonfinite_chunk_rejected(self):
        x = np.zeros((50,7)); x[0,0] = np.nan
        with self.assertRaises(ValueError): schedule_actions(x,0,0)

if __name__ == '__main__': unittest.main()
