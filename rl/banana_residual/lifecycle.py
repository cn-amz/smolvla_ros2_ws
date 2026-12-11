"""Owned worker watchdog, installed before native model imports."""
import os,signal,threading

def watch_parent(expected_pid):
    stop=threading.Event()
    def run():
        while not stop.wait(.25):
            if os.getppid()!=expected_pid:
                # Only kill a session group when this worker is its leader.
                # Simulation children kill themselves; worker leaders own the tree.
                if os.getpgrp()==os.getpid():os.killpg(os.getpid(),signal.SIGKILL)
                else:os.kill(os.getpid(),signal.SIGKILL)
                return
    threading.Thread(target=run,daemon=True).start()
    return stop
