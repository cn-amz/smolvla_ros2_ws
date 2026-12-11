"""Keep ROS test logging writable in constrained CI/sandbox environments."""

import os
from pathlib import Path


_LOG_DIR = Path("/tmp/smolvla_ros_logs")
_LOG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("ROS_LOG_DIR", str(_LOG_DIR))
