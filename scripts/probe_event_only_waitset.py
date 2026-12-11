"""Minimal ROS-only reproduction of empty immediate waits with unread data.

No robot, MuJoCo, inference or executor threads. Use an isolated ROS_DOMAIN_ID.
Models the executor's temporary exclusion of an already scheduled subscription
while that subscription's QoS event waitables remain in the wait set.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import rclpy
from rclpy.impl.implementation_singleton import rclpy_implementation as impl
from rclpy.utilities import get_rmw_implementation_identifier
from std_msgs.msg import Float32


def run():
    rclpy.init()
    node = rclpy.create_node('event_only_waitset_probe')
    subscription = node.create_subscription(Float32, '/waitset_probe/data', lambda msg: None, 1)
    publisher = node.create_publisher(Float32, '/waitset_probe/data', 1)
    rows = []
    try:
        deadline = time.monotonic() + 5
        while publisher.get_subscription_count() < 1:
            if time.monotonic() > deadline:raise RuntimeError('discovery timeout')
            time.sleep(.01)
        handlers = subscription.event_handlers
        with ExitStack() as stack:
            stack.enter_context(node.context.handle)
            for handler in handlers:stack.enter_context(handler)
            def sample(phase):
                # Rebuild exactly as the rclpy executor does for each wait.
                waitset = impl.WaitSet(0, 0, 0, 0, 0, len(handlers), node.context.handle)
                waitset.clear_entities()
                for handler in handlers:handler.add_to_wait_set(waitset)
                start = time.monotonic_ns()
                waitset.wait(20_000_000)
                duration = time.monotonic_ns() - start
                ready = [handler.is_ready(waitset) for handler in handlers]
                rows.append(dict(phase=phase, wall_ns=duration, ready=ready))
                for handler, is_ready in zip(handlers, ready):
                    if is_ready:handler.take_data()
            for _ in range(5):sample('before_publish')
            publisher.publish(Float32(data=42.0))
            time.sleep(.05)
            for _ in range(20):sample('unread_subscription_excluded')
            with subscription.handle:
                taken = subscription.handle.take_message(Float32, False)
            if taken is None:raise RuntimeError('message did not arrive')
            for _ in range(5):sample('after_take')
        return dict(rmw=get_rmw_implementation_identifier(),
                    event_types=[str(handler.event_type) for handler in handlers],
                    taken_value=float(taken[0].data), samples=rows)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for phase in dict.fromkeys(row['phase'] for row in result['samples']):
        rows = [row for row in result['samples'] if row['phase'] == phase]
        print(phase, 'mean_ms=', sum(row['wall_ns'] for row in rows)/len(rows)/1e6,
              'ready_count=', sum(any(row['ready']) for row in rows))
