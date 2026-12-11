import unittest
from types import SimpleNamespace
from smolvla_policy_client.recovery import SessionWorker


class RecoveryTest(unittest.TestCase):
    def test_late_pre_pause_result_is_discarded_but_new_result_passes(self):
        results = iter([SimpleNamespace(observed_ns=99), SimpleNamespace(observed_ns=101), None])
        worker = SimpleNamespace(take_result=lambda: next(results))
        session = SessionWorker(worker, 100)
        self.assertIsNone(session.take_result())
        self.assertEqual(session.take_result().observed_ns, 101)
        self.assertIsNone(session.take_result())

    def test_controller_close_does_not_shutdown_session_worker(self):
        closed = []
        worker = SimpleNamespace(close=lambda: closed.append(True))
        SessionWorker(worker, 0).close()
        self.assertEqual(closed, [])
