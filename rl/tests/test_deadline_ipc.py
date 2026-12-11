"""Real socketpair regressions: blocked sends, incomplete frames and orphan cleanup."""
import os
import signal
import struct
import subprocess
import sys
import threading
import time
from multiprocessing import Pipe
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from banana_residual import ipc


def pair(**kw):
    a, b = Pipe()
    return ipc.DeadlineConnection(a, **kw), b


def test_compatible_numpy_payload():
    a, b = pair()
    image = np.arange(256*256*3, dtype=np.uint8).reshape(256,256,3)
    def peer():
        received = b.recv()
        b.send(received)
    t = threading.Thread(target=peer); t.start()
    try:
        result = a.request({'image': image}, timeout=2)
        np.testing.assert_array_equal(result['image'], image)
    finally:
        a.close(); b.close(); t.join(2)


@pytest.mark.parametrize('frame', [b'\x00', struct.pack('!i', 20)+b'abc'])
@pytest.mark.parametrize('eof', [False, True])
def test_incomplete_frame_timeout_or_eof(frame, eof):
    a,b = pair(); os.write(b.fileno(), frame)
    if eof: b.close()
    start=time.monotonic()
    try:
        with pytest.raises(ipc.WorkerDied if eof else ipc.CommunicationTimeout):
            a.recv(timeout=.08)
        assert time.monotonic()-start < .5
        assert a.closed
    finally: a.close(); b.close()


def test_blocked_send_has_deadline_and_poisoned_channel():
    a,b=pair(); start=time.monotonic()
    try:
        with pytest.raises(ipc.CommunicationTimeout): a.send(b'x'*8_000_000, timeout=.08)
        assert time.monotonic()-start < .5
        assert a.closed
    finally: a.close(); b.close()


def test_request_uses_one_total_budget():
    a,b=pair()
    def peer():
        time.sleep(.12)
        b.recv()
        time.sleep(.12)
        try: b.send('late')
        except (BrokenPipeError, OSError): pass
    t=threading.Thread(target=peer); t.start(); start=time.monotonic()
    try:
        with pytest.raises(ipc.CommunicationTimeout): a.request(b'x'*2_000_000, timeout=.19)
        assert .15 < time.monotonic()-start < .28
    finally: a.close(); t.join(1); b.close()


@pytest.mark.parametrize('outgoing', [False, True])
def test_oversize_rejected_before_frame_allocation(outgoing):
    a,b=pair(max_payload=100)
    try:
        if not outgoing: os.write(b.fileno(),struct.pack('!i',101))
        with pytest.raises(ipc.ProtocolError):
            a.send(b'x'*101) if outgoing else a.recv(timeout=.1)
        assert a.closed
    finally: a.close(); b.close()


def test_cleanup_kills_grandchild_after_leader_exited(tmp_path):
    pidfile=tmp_path/'pid'
    child=subprocess.Popen([sys.executable,'-c',
        'import subprocess,sys; p=subprocess.Popen([sys.executable,"-c","import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(90)"]); open(sys.argv[1],"w").write(str(p.pid))',str(pidfile)],start_new_session=True)
    child.wait(timeout=3)
    grandchild=int(pidfile.read_text())
    def live():
        path=Path(f'/proc/{grandchild}/stat')
        return path.exists() and path.read_text().split()[2] != 'Z'
    try:
        assert live()
        start=time.monotonic(); ipc.cleanup_process_group(child, timeout=.2)
        assert time.monotonic()-start < .7
        deadline=time.monotonic()+1
        while live() and time.monotonic()<deadline: time.sleep(.01)
        assert not live()
    finally:
        try: os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError: pass

@pytest.mark.parametrize('kind,exception', [('physics',ipc.RemotePhysicsError),('infrastructure',ipc.InfrastructureError),('storage',ipc.RemoteWorkerError),(None,ipc.RemoteWorkerError)])
def test_env_error_classification(kind,exception):
    from banana_residual.env import BananaResidualEnv
    a,b=pair(); env=BananaResidualEnv.__new__(BananaResidualEnv); env.conn=a
    b.send({'ok':False,'error':'failed','worker_kind':kind})
    try:
        with pytest.raises(exception): env._recv(.1)
    finally: a.close(); b.close()


def test_env_close_cleans_group_after_worker_exit(tmp_path):
    from banana_residual.env import BananaResidualEnv
    pidfile=tmp_path/'pid'
    child=subprocess.Popen([sys.executable,'-c',
        'import subprocess,sys; p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(90)"]); open(sys.argv[1],"w").write(str(p.pid))',str(pidfile)],start_new_session=True)
    child.wait(timeout=3); pid=int(pidfile.read_text())
    env=BananaResidualEnv.__new__(BananaResidualEnv)
    env.closed=False;env.child=child;env.conn,other=pair()
    env.log=(tmp_path/'log').open('w');env.trace=(tmp_path/'trace').open('w')
    try:
        env.close()
        deadline=time.monotonic()+1
        while Path(f'/proc/{pid}/stat').exists() and Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z' and time.monotonic()<deadline: time.sleep(.01)
        assert not Path(f'/proc/{pid}/stat').exists() or Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z'
        assert env.conn.closed and env.log.closed and env.trace.closed
    finally:
        other.close()
        try: os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError: pass
