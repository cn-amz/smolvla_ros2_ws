"""Safety gates must reject cherry-picking, incomplete pairs and protocol drift."""
import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SCRIPT=ROOT/'scripts/monitor_residual_training.py'

class MonitorTests(unittest.TestCase):
 def setUp(self):
  self.assertTrue(SCRIPT.exists(),'independent training monitor is missing')
  spec=importlib.util.spec_from_file_location('training_monitor',SCRIPT)
  self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m)
 def rows(self,final=(101,102,103,104,105)):
  rows=[]
  for method in ['zero','fixed_grip',*[f'ppo:{step}' for step in (8192,16384,32768,65536,81920)]]:
   success={101,102,103} if method=='zero' else {101,102,103,104,105} if method=='fixed_grip' else set(final) if method=='ppo:81920' else set(range(101,109))
   rows.extend(dict(method=method,base_seed=s,outcome='success' if s in success else 'timeout') for s in range(101,109))
  return rows
 def test_qualifying_final_model_opens_replication_gate(self):
  a=self.m.assess_rows(self.rows())
  self.assertTrue(a['replicate']);self.assertEqual(a['final_vs_zero'],{'rescued':[104,105],'lost':[]})
 def test_good_early_checkpoint_cannot_hide_bad_final_model(self):
  self.assertFalse(self.m.assess_rows(self.rows((101,102,103)))['replicate'])
 def test_equal_success_count_cannot_hide_lost_base_success(self):
  self.assertFalse(self.m.assess_rows(self.rows((102,103,104,105,106)))['replicate'])
 def test_new_model_limit_closes_gate(self):
  rows=self.rows();rows[-1]['outcome']='model_limit'
  self.assertFalse(self.m.assess_rows(rows)['replicate'])
 def test_any_stage_physics_error_closes_gate(self):
  rows=self.rows();rows[16]['outcome']='physics_error'
  self.assertFalse(self.m.assess_rows(rows)['replicate'])
 def test_duplicate_missing_unknown_and_holdout_rows_are_rejected(self):
  for mutate in [lambda r:r[:-1],lambda r:r+[r[0]],lambda r:[dict(r[0],base_seed=2001)]+r[1:],lambda r:[dict(r[0],outcome='unknown')]+r[1:]]:
   with self.subTest(mutate=mutate):
    with self.assertRaises(ValueError):self.m.assess_rows(mutate(self.rows()))
 def test_replication_config_only_changes_training_seed(self):
  cfg=json.loads((ROOT/'rl/configs/residual_ppo_81920_trilinear_arm_bias_guard_v1.json').read_text())
  self.assertEqual(self.m.seed_variant(cfg,43),dict(cfg,seed=43))
  for seed in [42,45,True,'43']:
   with self.assertRaises(ValueError):self.m.seed_variant(cfg,seed)
 def test_candidate_validation_rejects_changed_physics_reward_or_budget(self):
  base={'seed':42,'total_timesteps':81920,'residual_gain':.2,'contact_guard':True}
  self.m.validate_variant(dict(base,seed=44),base)
  for key,value in [('total_timesteps',163840),('residual_gain',.4),('contact_guard',False)]:
   with self.assertRaises(ValueError):self.m.validate_variant(dict(base,seed=43,**{key:value}),base)
 def test_pid_identity_detects_reuse_and_exit(self):
  import os,subprocess,time
  p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)'])
  try:
   identity=self.m.process_identity(p.pid)
   self.assertTrue(self.m.same_process(identity))
   self.assertFalse(self.m.same_process(dict(identity,start_ticks='0')))
  finally:p.terminate();p.wait(timeout=5)
  self.assertFalse(self.m.same_process(identity))
 def test_low_resources_or_busy_gpu_prevent_launch(self):
  self.assertEqual(self.m.resource_reasons(20*1024**3,8*1024**3,4096,''),[])
  for disk,ram,gpu,procs in [(1024,8*1024**3,4096,''),(20*1024**3,1024,4096,''),(20*1024**3,8*1024**3,1024,''),(20*1024**3,8*1024**3,4096,'123, other_job')]:
   self.assertTrue(self.m.resource_reasons(disk,ram,gpu,procs))
 def test_progress_reader_ignores_only_uncommitted_last_line(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'episodes.jsonl';p.write_text('{"outcome":"success"}\n{"out')
   self.assertEqual(self.m.read_journal(p),[{'outcome':'success'}])
   p.write_text('BAD\n')
   with self.assertRaises(ValueError):self.m.read_journal(p)
 def test_monitor_lock_excludes_second_monitor(self):
  with tempfile.TemporaryDirectory() as d:
   with self.m.monitor_lock(Path(d)/'lock'):
    with self.assertRaises(BlockingIOError):
     with self.m.monitor_lock(Path(d)/'lock'):pass

 def make_completed_run(self,folder,final=(101,102,103,104,105)):
  run=folder/'run';out=folder/'monitor';out.mkdir();(run/'training').mkdir(parents=True);(run/'evaluation').mkdir()
  def write(rel,value):p=run/rel;p.write_text(json.dumps(value))
  cfg=json.loads((ROOT/'rl/configs/residual_ppo_81920_trilinear_arm_bias_guard_v1.json').read_text())
  write('config.json',cfg);write('status.json',{'status':'completed'});write('plan.json',{'source_sha256':{}})
  write('training/result.json',{'status':'completed','actual_timesteps':81920})
  names={f'ppo:{step}':f"ppo:{run/'milestones'/f'step-{step:08d}'}" for step in (8192,16384,32768,65536,81920)}
  rows=[dict(r,method=names.get(r['method'],r['method'])) for r in self.rows(final)]
  (run/'evaluation/episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
  methods=['zero','fixed_grip',*names.values()]
  protocol={k:cfg[k] for k in ('volume_measure','gravity_compensation','wrist_camera_convention','contact_guard_protocol','arm_residual_multiplier','residual_gain','max_episode_steps')}
  write('evaluation/protocol.json',dict(protocol,seeds=list(range(101,109)),methods=methods))
  counts={m:{o:sum(r['method']==m and r['outcome']==o for r in rows) for o in ('success','drop','timeout','model_limit','physics_error')} for m in methods}
  write('evaluation/summary.json',dict(status='completed',normalization_frozen=True,checkpoints_unchanged=True,summary=counts))
  curve=[dict(method='ppo' if m.startswith('ppo:') else m,training_steps=int(Path(m[4:]).name[5:]) if m.startswith('ppo:') else 0,**counts[m]) for m in methods]
  write('learning-curve.json',{'rows':curve})
  (run/'training/updates.jsonl').write_text(''.join(json.dumps(dict(timesteps=step,metrics={'loss':.1}))+'\n' for step in range(512,81921,512)))
  (run/'training/training_episodes.jsonl').write_text(json.dumps(dict(training_step=600,outcome='success'))+'\n')
  return run,out
 def test_complete_artifact_analysis_writes_all_stages_and_pairing(self):
  with tempfile.TemporaryDirectory() as d:
   run,out=self.make_completed_run(Path(d));a=self.m.analyze(run,out)
   self.assertTrue(a['replicate']);self.assertEqual(a['counts']['ppo:81920']['success'],5)
   self.assertEqual(a['training_windows'][0]['n'],1)
   self.assertTrue((out/'analysis-seed42.md').exists())
   self.m.aggregate(out,[a]);self.assertEqual(json.loads((out/'aggregate.json').read_text())['mean_success_rate'],.625)
 def test_summary_disagreement_is_not_used_to_start_training(self):
  with tempfile.TemporaryDirectory() as d:
   run,out=self.make_completed_run(Path(d));p=run/'evaluation/summary.json';s=json.loads(p.read_text());s['summary']['zero']['success']=8;p.write_text(json.dumps(s))
   with self.assertRaises(ValueError):self.m.analyze(run,out)
 def test_missing_updates_or_nan_prevent_analysis(self):
  for content in ['',json.dumps(dict(timesteps=512,metrics={'loss':float('nan')}))+'\n']:
   with tempfile.TemporaryDirectory() as d:
    run,out=self.make_completed_run(Path(d));(run/'training/updates.jsonl').write_text(content)
    with self.assertRaises(ValueError):self.m.analyze(run,out)
 def test_supervisor_stops_after_bad_final_result_without_launch(self):
  import os
  with tempfile.TemporaryDirectory() as d:
   run,out=self.make_completed_run(Path(d),(101,102,103))
   (out/'plan.json').write_text(json.dumps(dict(source_sha256={},initial_identity=self.m.process_identity(os.getpid()))))
   self.m.supervise(out,run)
   state=json.loads((out/'monitor-state.json').read_text())
   self.assertEqual(state['status'],'completed');self.assertEqual(len(state['runs']),1)
   self.assertFalse((out/'launch-seed43.json').exists())
 def test_supervisor_stop_file_leaves_training_untouched(self):
  import os
  with tempfile.TemporaryDirectory() as d:
   run,out=self.make_completed_run(Path(d));identity=self.m.process_identity(os.getpid())
   (out/'plan.json').write_text(json.dumps(dict(source_sha256={},initial_identity=identity)))
   (out/'monitor.stop').touch();self.m.supervise(out,run)
   self.assertEqual(json.loads((out/'monitor-state.json').read_text())['status'],'stopped')
   self.assertTrue(self.m.same_process(identity))

 def test_training_physics_error_blocks_replication_even_with_clean_eval(self):
  with tempfile.TemporaryDirectory() as d:
   run,out=self.make_completed_run(Path(d))
   (run/'training/training_episodes.jsonl').write_text(json.dumps(dict(training_step=600,outcome='physics_error'))+'\n')
   a=self.m.analyze(run,out)
   self.assertFalse(a['safety_ok']);self.assertFalse(a['replicate'])
 def test_hung_launch_without_artifacts_ages_from_persisted_start(self):
  import time
  with tempfile.TemporaryDirectory() as d:
   snapshot=self.m.progress(Path(d)/'not-created',started_unix=time.time()-1300)
   self.assertGreaterEqual(snapshot['seconds_since_progress'],1300)

if __name__=='__main__':unittest.main()
