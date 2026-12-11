"""Owned subprocess shutdown test with real disposable CPU processes only."""
import os,signal,subprocess,sys,tempfile,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import run_residual_learning_curve as launcher

class TrainingLauncherTests(unittest.TestCase):
 def test_stop_handler_reaps_the_owned_child(self):
  self.assertTrue(callable(getattr(launcher,'run_command',None)), 'launcher must own and stop its child')
  with tempfile.TemporaryDirectory() as folder:
   marker=Path(folder)/'child.pid';log=Path(folder)/'child.log'
   child_code=f"import os,time; from pathlib import Path; Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(60)"
   parent_code=f"import sys;sys.path[:0]=[{str(ROOT/'scripts')!r},{str(ROOT/'rl')!r}]; from pathlib import Path;from run_residual_learning_curve import run_command,install_stop_handlers;install_stop_handlers();run_command([sys.executable,'-c',{child_code!r}],Path({str(log)!r}))"
   parent=subprocess.Popen([sys.executable,'-c',parent_code],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
   child_pid=None
   try:
    deadline=time.monotonic()+10
    while not marker.exists() and time.monotonic()<deadline and parent.poll() is None:time.sleep(.02)
    self.assertTrue(marker.exists(),'fixture child did not start')
    child_pid=int(marker.read_text());self.assertGreater(child_pid,1)
    parent.send_signal(signal.SIGTERM);parent.wait(timeout=10)
    self.assertNotEqual(parent.returncode,0)
    with self.assertRaises(ProcessLookupError):os.kill(child_pid,0)
   finally:
    if parent.poll() is None:parent.terminate();parent.wait(timeout=10)
    if child_pid is not None:
     try:os.kill(child_pid,signal.SIGTERM)
     except ProcessLookupError:pass

 def test_completed_checkpoint_can_enter_evaluation_without_retraining(self):
  self.assertTrue(callable(getattr(launcher,'evaluation_training_directory',None)), 'completed checkpoints need an evaluation-only recovery path')
  with tempfile.TemporaryDirectory() as folder:
   p=Path(folder);cfg={'total_timesteps':81920};(p/'config.json').write_text(__import__('json').dumps(cfg))
   with self.assertRaises(FileNotFoundError):launcher.evaluation_training_directory(p,cfg)
