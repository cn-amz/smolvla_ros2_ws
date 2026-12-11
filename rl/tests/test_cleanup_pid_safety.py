"""All signal syscalls mocked: reject broadcast IDs and implicit mock-to-int conversion."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from banana_residual import ipc


class CleanupPidSafetyTests(unittest.TestCase):
    def test_unsafe_identifiers_never_reach_signal_syscall(self):
        # os.killpg(1, sig) can become kill(-1, sig), a user-wide broadcast.
        # MagicMock.__index__ defaults to 1. Never issue actual signals here.
        for pid in (MagicMock(), 1, 0, -1, True, None, 42.0, '42', os.getpgrp()):
            child = MagicMock(); child.pid = pid
            with self.subTest(pid_type=type(pid).__name__, pid=repr(pid)), \
                    patch.object(ipc.os, 'killpg') as send:
                with self.assertRaises(ValueError):
                    ipc.cleanup_process_group(child, timeout=0)
                send.assert_not_called()

    def test_valid_owned_identifier_keeps_bounded_cleanup(self):
        child = MagicMock(); child.pid = 987654321
        with patch.object(ipc.os, 'killpg') as send:
            ipc.cleanup_process_group(child, timeout=0)
        self.assertEqual([call.args[0] for call in send.call_args_list], [child.pid, child.pid])
        child.wait.assert_called_once()


if __name__ == '__main__': unittest.main()
