"""Diagnostic-only executor counters; enabled solely by the flow trace hook.

Counters are thread-local and buffered. Native debugger attachment, when enabled,
is restricted to the explicitly named diagnostic ancestor and its descendants.
"""
import atexit
import ctypes
import functools
import json
import os
from pathlib import Path
import sys
import threading
import time

ROWS = []
WAIT_SAMPLES = []
LOCAL = threading.local()


def measure(original, name):
    @functools.wraps(original)
    def measured(*args, **kwargs):
        start = time.monotonic_ns()
        cpu = time.thread_time_ns()
        result = None
        try:
            result = original(*args, **kwargs)
            return result
        finally:
            end = time.monotonic_ns()
            used = time.thread_time_ns() - cpu
            bucket = start // 1_000_000_000
            if not hasattr(LOCAL, 'counts'):
                LOCAL.counts = {}
            label = name + ('.' + str(args[1]) if name == 'WaitSet.get_ready_entities' else '')
            key = (bucket, label)
            row = LOCAL.counts.get(key)
            if row is None:
                row = dict(second=bucket, tid=threading.get_native_id(),
                           thread=threading.current_thread().name, stage=label,
                           count=0, wall_ns=0, cpu_ns=0, max_ns=0,
                           under_100us=0, over_5ms=0, nonempty=0, true=0)
                LOCAL.counts = {k: v for k, v in LOCAL.counts.items() if k[0] == bucket}
                LOCAL.counts[key] = row
                ROWS.append(row)
            duration = end - start
            row['count'] += 1
            row['wall_ns'] += duration
            row['cpu_ns'] += used
            row['max_ns'] = max(row['max_ns'], duration)
            row['under_100us'] += duration < 100_000
            row['over_5ms'] += duration > 5_000_000
            if name == 'WaitSet.get_ready_entities':row['nonempty'] += bool(result)
            if isinstance(result, bool):row['true'] += result
            if name == 'WaitSet.wait' and duration < 100_000 and len(WAIT_SAMPLES) < 30:
                frame = sys._getframe(1)
                values = frame.f_locals
                subscriptions = values.get('subscriptions', [])
                nodes = values.get('nodes_to_use', [])
                snapshot = dict(at_ns=end, timeout_ns=args[1],
                    included=[s.topic_name for s in subscriptions],
                    subscriptions=[dict(topic=s.topic_name, pending=s._executor_event,
                        group_active=s.callback_group._active_entity is not None)
                        for n in nodes for s in n.subscriptions],
                    events=[str(getattr(w, 'event_type', type(w).__name__))
                        for w in values.get('waitables', [])])
                if any(s['pending'] for s in snapshot['subscriptions']):
                    WAIT_SAMPLES.append(snapshot)
    return measured


def install():
    import rclpy.executors as executors
    from rclpy.guard_condition import GuardCondition
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    from concurrent.futures import ThreadPoolExecutor
    for cls, methods in [
        (executors._rclpy.WaitSet, ['wait', 'get_ready_entities', 'is_ready']),
        (executors.Executor, ['wait_for_ready_callbacks', '_make_handler', '_take_subscription']),
        (GuardCondition, ['trigger']),
        (MutuallyExclusiveCallbackGroup, ['beginning_execution', 'ending_execution']),
        (ThreadPoolExecutor, ['submit']),
    ]:
        for method in methods:
            setattr(cls, method, measure(getattr(cls, method), cls.__name__ + '.' + method))
    if 'SMOLVLA_TRACE_SWITCH_INTERVAL' in os.environ:
        sys.setswitchinterval(float(os.environ['SMOLVLA_TRACE_SWITCH_INTERVAL']))
    folder = Path(os.environ['SMOLVLA_TRACE_DIR'])
    folder.mkdir(parents=True, exist_ok=True)
    if 'SMOLVLA_TRACE_PTRACER_PID' in os.environ:
        tracer = int(os.environ['SMOLVLA_TRACE_PTRACER_PID'])
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(0x59616d61, tracer, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), 'PR_SET_PTRACER failed')
    (folder / 'bridge-probe.json').write_text(json.dumps(dict(
        pid=os.getpid(), switch_interval=sys.getswitchinterval(),
        remove_command_events=os.environ.get('SMOLVLA_TRACE_REMOVE_COMMAND_EVENTS')=='1',
        executor=os.environ.get('SMOLVLA_TRACE_BRIDGE_EXECUTOR', 'default'))))
    def flush():
        (folder / 'executor-counters.json').write_text(json.dumps(ROWS))
        (folder / 'wait-samples.json').write_text(json.dumps(WAIT_SAMPLES, indent=2))
    atexit.register(flush)
