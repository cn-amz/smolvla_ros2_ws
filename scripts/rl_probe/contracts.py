"""Time contracts shared by the synchronous resource probe and its tests."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'gello_teleop'))
from smolvla_edge_deploy.edge.scheduler import ActionChunkScheduler
from smolvla_edge_deploy.edge.autonomy_types import InferenceResult


def schedule_actions(chunk, observed_ns, start_ns):
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.publish(InferenceResult(chunk, observed_ns, observed_ns, observed_ns,
                                     rtc_used=True), start_ns)
    return np.asarray([scheduler.next_action_at(start_ns + j * 10_000_000).action
                       for j in range(5)], dtype=np.float32)


def rtc_leftover(previous, previous_ns, now_ns):
    if previous is None:
        return None
    consumed = max(0, round((now_ns - previous_ns) / 20_000_000))
    return previous[min(consumed, len(previous)):]


def require_transition_dt(before, after):
    if not np.isfinite(after) or abs(after - before - .05) > 1e-8:
        raise ValueError(f'Expected 0.05 s transition, got {after-before}')
