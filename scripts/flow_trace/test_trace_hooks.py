import importlib.util,time,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('trace_hooks',Path(__file__).with_name('trace_hooks.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class TraceTests(unittest.TestCase):
 def test_executor_counter_preserves_result_and_exception(self):
  probe_spec=importlib.util.spec_from_file_location('executor_probe',Path(__file__).with_name('executor_probe.py'))
  probe=importlib.util.module_from_spec(probe_spec);probe_spec.loader.exec_module(probe)
  def original(value):
   if value<0:raise ValueError('same error')
   return value+1
  fn=probe.measure(original,'unit.sample')
  self.assertEqual(fn(3),4)
  with self.assertRaisesRegex(ValueError,'same error'):fn(-1)
  self.assertEqual(sum(row['count'] for row in probe.ROWS),2)
 def test_preserves_return_error_and_measures_sleep(self):
  events=[]
  def original(value):
   time.sleep(.01)
   if value<0:raise ValueError('unchanged')
   return value+1
  fn=m.wrap(original,'sample',events.append)
  self.assertEqual(fn(4),5)
  with self.assertRaisesRegex(ValueError,'unchanged'):fn(-1)
  self.assertEqual(len(events),2)
  self.assertGreater(events[0]['end_ns']-events[0]['start_ns'],8_000_000)
  self.assertLess(events[0]['cpu_ns'],events[0]['end_ns']-events[0]['start_ns'])
  self.assertEqual(events[1]['error'],'ValueError')
if __name__=='__main__':unittest.main()
