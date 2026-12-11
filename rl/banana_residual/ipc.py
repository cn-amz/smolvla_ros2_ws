"""Deadline-bounded framing for trusted local multiprocessing socket connections.

A wrapper exclusively owns the connection: never mix its raw I/O with Connection
send/recv. Pickle is intentionally restricted to our private inherited socketpair.
No helper threads survive a timeout; incomplete frames poison the connection.
"""
import os
import pickle
import select
import signal
import struct
import subprocess
import time
from multiprocessing.reduction import ForkingPickler


class InfrastructureError(RuntimeError):
    """A worker or its transport failed, rather than an application operation."""


class CommunicationTimeout(InfrastructureError, TimeoutError):
    pass


class WorkerDied(InfrastructureError):
    pass


class ProtocolError(InfrastructureError):
    pass


class RemoteWorkerError(RuntimeError):
    """Remote application failure; unknown programming errors are not retryable."""


class RemotePhysicsError(RemoteWorkerError):
    pass


class DeadlineConnection:
    def __init__(self, connection, max_payload=64 * 1024 * 1024):
        self.connection = connection
        self.max_payload = max_payload
        os.set_blocking(connection.fileno(), False)

    @property
    def closed(self):
        return self.connection.closed

    def fileno(self):
        return self.connection.fileno()

    def close(self):
        self.connection.close()

    @staticmethod
    def _deadline(timeout, deadline):
        return time.monotonic() + timeout if deadline is None else deadline

    def _wait(self, deadline, writing=False):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CommunicationTimeout('worker communication deadline expired')
        fd = self.fileno()
        readable, writable, _ = select.select([] if writing else [fd], [fd] if writing else [], [], remaining)
        if not (readable or writable):
            raise CommunicationTimeout('worker communication deadline expired')

    def _write(self, data, deadline):
        view = memoryview(data)
        while view:
            self._wait(deadline, writing=True)
            try:
                count = os.write(self.fileno(), view)
            except (BlockingIOError, InterruptedError):
                continue
            if not count:
                raise WorkerDied('worker connection closed during send')
            view = view[count:]

    def _read(self, size, deadline):
        result = bytearray()
        while len(result) < size:
            self._wait(deadline)
            try:
                chunk = os.read(self.fileno(), min(size - len(result), 1024 * 1024))
            except (BlockingIOError, InterruptedError):
                continue
            if not chunk:
                raise WorkerDied('worker connection closed during frame receive')
            result.extend(chunk)
        return result

    def _failed(self, exc):
        self.close()
        if isinstance(exc, InfrastructureError):
            raise exc
        raise WorkerDied(f'worker connection failed: {exc}') from exc

    def send(self, obj, timeout=120, *, deadline=None):
        deadline = self._deadline(timeout, deadline)
        if self.closed:
            raise WorkerDied('worker connection is closed')
        payload = ForkingPickler.dumps(obj)
        try:
            if len(payload) > self.max_payload:
                raise ProtocolError('outgoing worker frame exceeds payload limit')
            self._write(struct.pack('!i', len(payload)), deadline)
            self._write(payload, deadline)
        except (InfrastructureError, OSError) as exc:
            self._failed(exc)

    def recv(self, timeout=120, *, deadline=None):
        deadline = self._deadline(timeout, deadline)
        if self.closed:
            raise WorkerDied('worker connection is closed')
        try:
            size, = struct.unpack('!i', self._read(4, deadline))
            if size < 0 or size > self.max_payload:
                raise ProtocolError('invalid or oversized worker frame')
            payload = self._read(size, deadline)
        except (InfrastructureError, OSError) as exc:
            self._failed(exc)
        try:
            result = pickle.loads(payload)
        except (pickle.UnpicklingError, EOFError) as exc:
            self.close()
            raise ProtocolError('invalid worker pickle') from exc
        if time.monotonic() >= deadline:
            self.close()
            raise CommunicationTimeout('worker decode exceeded communication deadline')
        return result

    def request(self, obj, timeout=120):
        deadline = time.monotonic() + timeout
        self.send(obj, deadline=deadline)
        return self.recv(deadline=deadline)


def cleanup_process_group(child, timeout=2):
    """Terminate only a child started with start_new_session=True and its group.

    The PID remains our owned PGID even when the worker leader has already exited.
    SIGKILL follows TERM after a bounded grace period, including for grandchildren.
    """
    pgid = child.pid
    # MagicMock.__index__ defaults to 1. On Linux killpg(1, sig) becomes
    # kill(-1, sig), broadcasting to permitted processes. Reject special IDs
    # and coercible objects before any signal syscall.
    if type(pgid) is not int or pgid <= 1:
        raise ValueError('refusing unsafe process group ID; expected an integer greater than 1')
    if pgid == os.getpgrp():
        raise ValueError('refusing to terminate our own process group')
    def send(sig):
        try:
            os.killpg(pgid, sig)
            return True
        except ProcessLookupError:
            return False
    if send(signal.SIGTERM):
        deadline = time.monotonic() + max(0, timeout)
        while time.monotonic() < deadline:
            child.poll()  # Reap the leader promptly, even if descendants remain.
            if not send(0):
                break
            time.sleep(min(.02, max(0, deadline - time.monotonic())))
        send(signal.SIGKILL)
    try:
        child.wait(timeout=max(.1, timeout))
    except subprocess.TimeoutExpired:
        pass
