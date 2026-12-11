import sys,tempfile,unittest,json,hashlib,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from banana_residual.startup import verified_hashes
from banana_residual.evaluation import CaseStore,run_cases

class StartupChecks(unittest.TestCase):
 def test_hash_cache_invalidates_same_size_rewrite_and_does_not_hide_mismatch(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);f=p/'model';f.write_bytes(b'abcd');expected={'model':hashlib.sha256(b'abcd').hexdigest()}
   _,a=verified_hashes(p,expected,p/'cache.json');self.assertEqual(a['hashed_files'],1)
   _,b=verified_hashes(p,expected,p/'cache.json');self.assertEqual(b['cache_hits'],1)
   stamp=f.stat();f.write_bytes(b'efgh');os.utime(f,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
   with self.assertRaisesRegex(RuntimeError,'checksum'):verified_hashes(p,expected,p/'cache.json')

class RecoveryChecks(unittest.TestCase):
 def test_error_case_is_durable_and_next_case_uses_new_runner_resume_skips_both(self):
  with tempfile.TemporaryDirectory() as t:
   store=CaseStore(Path(t));created=[]
   class Runner:
    def run(self,seed,method):
     if seed==1:raise TimeoutError('injected')
     return dict(base_seed=seed,method=method,outcome='success')
    def close(self):pass
   def factory():created.append(1);return Runner()
   run_cases([(1,'original'),(2,'original')],store,factory,recoverable=(TimeoutError,))
   self.assertEqual(len(created),2)
   rows=store.load();self.assertEqual([x['outcome'] for x in rows],['infrastructure_error','success'])
   run_cases([(1,'original'),(2,'original')],store,factory,recoverable=(TimeoutError,))
   self.assertEqual(len(created),2)
 def test_programming_error_is_not_swallowed_or_marked_policy_failure(self):
  with tempfile.TemporaryDirectory() as t:
   class Runner:
    def run(self,*args):raise ValueError('bug')
    def close(self):pass
   store=CaseStore(Path(t))
   with self.assertRaises(ValueError):run_cases([(1,'original')],store,Runner,recoverable=(TimeoutError,))
   self.assertEqual(store.load(),[])
 def test_case_store_refuses_duplicate_and_ignores_uncommitted_temp(self):
  with tempfile.TemporaryDirectory() as t:
   store=CaseStore(Path(t));r=dict(base_seed=1,method='original',outcome='success')
   store.commit(r)
   with self.assertRaises(FileExistsError):store.commit(r)
   (store.folder/'partial.tmp').write_text('{')
   self.assertEqual(store.load(),[r])
if __name__=='__main__':unittest.main()

class RecoveryBounds(unittest.TestCase):
 def test_consecutive_errors_stop_after_three_and_all_are_committed(self):
  with tempfile.TemporaryDirectory() as t:
   class Runner:
    def run(self,*args):raise TimeoutError('stalled')
    def close(self):pass
   store=CaseStore(Path(t))
   with self.assertRaisesRegex(RuntimeError,'3 consecutive'):
    run_cases([(i,'original') for i in range(10)],store,Runner,recoverable=(TimeoutError,))
   self.assertEqual(len(store.load()),3)
 def test_factory_failures_are_recorded_without_policy_failure(self):
  with tempfile.TemporaryDirectory() as t:
   def factory():raise TimeoutError('startup')
   store=CaseStore(Path(t));run_cases([(1,'original')],store,factory,recoverable=(TimeoutError,))
   self.assertEqual(store.load()[0]['outcome'],'infrastructure_error')
 def test_strict_mode_bypasses_existing_cache(self):
  from unittest.mock import patch
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);(p/'m').write_bytes(b'test');expected={'m':hashlib.sha256(b'test').hexdigest()}
   verified_hashes(p,expected,p/'cache')
   with patch.dict(os.environ,{'SMOLVLA_STRICT_MODEL_HASH':'1'}):
    _,r=verified_hashes(p,expected,p/'cache');self.assertEqual(r['hashed_files'],1);self.assertEqual(r['cache_hits'],0)
 def test_infrastructure_errors_do_not_inflate_policy_failure_denominator(self):
  sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
  from evaluate_residual_ppo import summarize
  r=summarize([dict(base_seed=0,method='original',outcome='infrastructure_error'),dict(base_seed=0,method='reinforced',outcome='success')],1)
  self.assertEqual(r['original']['attempted'],1);self.assertEqual(r['original']['completed'],0)
  self.assertIsNone(r['original']['success_rate']);self.assertEqual(r['original']['errors'],1)
  self.assertEqual(r['paired']['completed'],0)
