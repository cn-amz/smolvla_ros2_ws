"""Resource failures must stop our job before starting another GPU phase."""
from pathlib import Path
import importlib
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('checkpoint_resources'),
                             'Recovery requires an explicit resource guard')
        self.module = importlib.import_module('checkpoint_resources')
        self.sample = {'gpu_used_mib': 15., 'gpu_total_mib': 8188.,
                       'gpu_free_mib': 7792., 'ram_available_mib': 18000.,
                       'disk_free_gib': 90., 'runtime_power_control': 'on',
                       'compute_pids': [], 'xids': []}

    def test_healthy_preflight_allows_launch(self):
        self.module.check_resources(self.sample, startup=True)

    def test_oversubscribed_gpu_ram_disk_or_unknown_state_stops(self):
        for key,value in [('gpu_used_mib',6145.),('ram_available_mib',3000.),
                          ('disk_free_gib',11.),('gpu_used_mib',float('nan'))]:
            sample={**self.sample,key:value}
            with self.assertRaises(RuntimeError): self.module.check_resources(sample)

    def test_sleep_or_xid_blocks_launch(self):
        for sample in [{**self.sample,'runtime_power_control':'auto'},
                       {**self.sample,'xids':['Xid120']}]:
            with self.assertRaises(RuntimeError): self.module.check_resources(sample,startup=True)

    def test_existing_compute_process_blocks_launch(self):
        with self.assertRaises(RuntimeError):
            self.module.check_resources({**self.sample,'compute_pids':[98765]},startup=True)
        self.module.check_resources({**self.sample,'compute_pids':[98765]})

    def test_cleanup_rejects_unowned_identifiers(self):
        for bad in [None,1,object()]:
            with self.assertRaises(ValueError): self.module.stop_owned_process(bad)

    def test_only_real_owned_process_group_is_stopped(self):
        child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True)
        try:
            self.module.stop_owned_process(child)
            self.assertIsNotNone(child.poll())
        finally:
            if child.poll() is None: child.kill();child.wait()

    def test_exited_leader_does_not_leave_descendant(self):
        self.module.enable_subreaper()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'pid'
            code=('import subprocess,sys; '
                  'p=subprocess.Popen([sys.executable,"-c",'
                  '"import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"]); '
                  'open(sys.argv[1],"w").write(str(p.pid))')
            child=self.module.launch_owned([sys.executable,'-c',code,str(path)])
            child.wait(timeout=5)
            descendant=int(path.read_text())
            try:
                self.module.stop_owned_process(child,grace=.1)
                with self.assertRaises(ProcessLookupError): os.kill(descendant,0)
            finally:
                try: os.kill(descendant,signal.SIGKILL)
                except ProcessLookupError: pass
                try: os.waitpid(descendant,0)
                except ChildProcessError: pass

    def test_interrupted_probe_is_reaped(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'pid'
            code='import os,sys,time; open(sys.argv[1],"w").write(str(os.getpid())); time.sleep(60)'
            def interrupt(signum,frame): raise KeyboardInterrupt()
            old=signal.signal(signal.SIGALRM,interrupt)
            signal.setitimer(signal.ITIMER_REAL,.2)
            try:
                with self.assertRaises(KeyboardInterrupt):
                    self.module.bounded_command([sys.executable,'-c',code,str(path)])
                with self.assertRaises(ProcessLookupError): os.kill(int(path.read_text()),0)
            finally:
                signal.setitimer(signal.ITIMER_REAL,0)
                signal.signal(signal.SIGALRM,old)
                if path.exists():
                    pid=int(path.read_text())
                    try: os.kill(pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    try: os.waitpid(pid,0)
                    except ChildProcessError: pass

    def test_failed_exit_still_observed_and_actual_duration_recorded(self):
        child=self.module.launch_owned([sys.executable,'-c','raise SystemExit(2)'])
        child.wait(timeout=5)
        observed=[]
        def bad_probe(): raise RuntimeError('failed resource probe')
        result=self.module.finish_owned_worker(child,bad_probe,observed.append,seconds=.03)
        self.assertTrue(result['post_worker_exit_observation_complete'])
        self.assertGreaterEqual(result['post_worker_exit_observation_s'],.03)
        self.assertTrue(result['post_worker_exit_observation_errors'])
        self.assertTrue(result['owned_process_group_gone'])

    def test_interrupt_during_exit_observation_is_recorded(self):
        child=self.module.launch_owned([sys.executable,'-c','pass'])
        child.wait(timeout=5)
        armed=False
        def interrupt(signum,frame): raise KeyboardInterrupt('observation interrupted')
        def snapshot():
            nonlocal armed
            if not armed:
                signal.setitimer(signal.ITIMER_REAL,.005)
                armed=True
            return {}
        old=signal.signal(signal.SIGALRM,interrupt)
        try:
            try:
                result=self.module.finish_owned_worker(child,snapshot,lambda sample:None,seconds=.03)
            except KeyboardInterrupt:
                self.fail('Interrupt escaped observation instead of being retained in evidence')
            self.assertTrue(result['post_worker_exit_observation_complete'])
            self.assertTrue(result['post_worker_exit_observation_errors'])
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,old)

    def test_detached_physics_watchdog_exit_is_reaped(self):
        self.module.enable_subreaper()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'pid'
            physics_code=('import os,sys,time; sys.path.insert(0,sys.argv[2]); '
                          'from banana_residual.lifecycle import watch_parent; '
                          'watch_parent(os.getppid()); '
                          'open(sys.argv[1],"w").write(str(os.getpid())); time.sleep(60)')
            parent_code=('import os,subprocess,sys,time\n'
                         f'p=subprocess.Popen([sys.executable,"-c",{physics_code!r},'
                         'sys.argv[1],sys.argv[2]],start_new_session=True)\n'
                         'while not os.path.exists(sys.argv[1]): time.sleep(.005)\n')
            child=self.module.launch_owned([sys.executable,'-c',parent_code,str(path),str(ROOT/'rl')])
            child.wait(timeout=5)
            descendant=int(path.read_text())
            try:
                result=self.module.finish_owned_worker(child,lambda:{},lambda sample:None,seconds=.4)
                with self.assertRaises(ProcessLookupError): os.kill(descendant,0)
                self.assertTrue(result['owned_descendants_gone'])
                self.assertEqual(result['remaining_owned_descendant_pids'],[])
            finally:
                try: os.kill(descendant,signal.SIGKILL)
                except ProcessLookupError: pass
                try: os.waitpid(descendant,0)
                except ChildProcessError: pass

    def test_interrupt_during_cleanup_does_not_abandon_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'ready'
            code=('import signal,sys,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); '
                  'open(sys.argv[1],"w").write("ready"); time.sleep(60)')
            child=self.module.launch_owned([sys.executable,'-c',code,str(path)])
            import time
            end=time.monotonic()+5
            while not path.exists() and time.monotonic()<end: time.sleep(.005)
            self.assertTrue(path.exists())
            def interrupt(signum,frame): raise KeyboardInterrupt('cleanup interrupted')
            old_handler=signal.signal(signal.SIGALRM,interrupt)
            original_stop=self.module.stop_owned_process
            try:
                signal.setitimer(signal.ITIMER_REAL,.005)
                with patch.object(self.module,'stop_owned_process',
                                  lambda worker:original_stop(worker,grace=.05)):
                    result=self.module.finish_owned_worker(child,lambda:{},lambda sample:None,seconds=.03)
                self.assertTrue(result['owned_process_group_gone'])
                self.assertIsNotNone(child.poll())
                self.assertTrue(result['post_worker_exit_observation_errors'])
                self.assertTrue(result['post_worker_exit_observation_complete'])
            finally:
                signal.setitimer(signal.ITIMER_REAL,0)
                signal.signal(signal.SIGALRM,old_handler)
                if child.poll() is None: child.kill(); child.wait()


if __name__ == '__main__': unittest.main()
