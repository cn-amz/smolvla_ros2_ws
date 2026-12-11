"""Exercise real Gym API logic with a deterministic stand-in for physics IPC."""
import sys,unittest,io,json,copy
from pathlib import Path
import numpy as np
import gymnasium as gym
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from banana_residual.env import BananaResidualEnv
from banana_residual.core import LiftTask

class LocalEnv(BananaResidualEnv):
 def __init__(self):
  gym.Env.__init__(self);self.max_steps=1;self.gamma=.99;self.episode=0;self.steps=0;self.origin=.5
  self.residual_gain=.2;self.contact_guard=True;self.model_validity_limits=True;self.base_seed=0
  self.task=LiftTask();self.last_action=np.zeros(7);self.ready=True;self.trace=io.StringIO()
  self.metrics=dict(flex_min_volume_ratios=[1.,1.,1.],contact_guard_active=False,sim_time=.5,state=[0.]*7,arm_qdot=[0.]*6,banana_center=[0.,0.,0.],banana_minus_pad_midpoint_world=[0.,0.,.1],banana_bottom_clearance_m=0.,pad_banana_contacts={'left_pad':0,'right_pad':0},pad_banana_normal_force_abs_sum_n={'left_pad':0.,'right_pad':0.},banana_table_contacts=1)
 def _request(self,command,**kwargs):
  if command=='reset':return dict(metrics=dict(self.metrics,sim_time=.5),base=np.zeros((5,7)),residual=np.zeros((5,7)))
  rows=[dict(self.metrics,sim_time=self.origin+(self.steps*5+i+1)*.01) for i in range(5)]
  return dict(rows=rows,metrics=rows[-1],base=np.zeros((5,7)),residual=np.zeros((5,7)))
 def close(self):pass

class EnvContracts(unittest.TestCase):
 def test_timeout_bootstraps_and_observation_is_finite(self):
  e=LocalEnv();obs,r,term,trunc,info=e.step(np.zeros(7))
  self.assertFalse(term);self.assertTrue(trunc);self.assertEqual(obs.shape,(74,));self.assertTrue(np.isfinite(obs).all());self.assertEqual(obs.dtype,np.float32)
  self.assertNotIn('episode',info);self.assertEqual(info['episode_id'],0)
  self.assertFalse(info['dropped']);self.assertAlmostEqual(info['sim_seconds'],.05)
  with self.assertRaises(RuntimeError):e.step(np.zeros(7))
 def test_success_beats_time_limit(self):
  e=LocalEnv();e.task.hold_ticks=195
  e.metrics.update(banana_bottom_clearance_m=.04,banana_table_contacts=0,pad_banana_contacts={'left_pad':1,'right_pad':1})
  _,_,term,trunc,info=e.step(np.zeros(7));self.assertTrue(term);self.assertFalse(trunc);self.assertTrue(info['is_success']);self.assertEqual(info['reward_terms']['success'],10)


class ModelValidityContracts(unittest.TestCase):
 def test_short_physical_transition_is_explicit_failure_not_timeout(self):
  class Limited(LocalEnv):
   def _request(self,command,**kwargs):
    r=super()._request(command,**kwargs);r['rows']=r['rows'][:3];r['metrics']=r['rows'][-1];r['model_limit']='banana_compression';return r
  e=Limited();_,reward,term,trunc,info=e.step(np.zeros(7))
  self.assertTrue(term);self.assertFalse(trunc);self.assertFalse(info['is_success']);self.assertFalse(info['dropped'])
  self.assertEqual(info['model_limit'],'banana_compression');self.assertEqual(info['reward_terms']['model_limit'],-5.)
  self.assertAlmostEqual(info['sim_seconds'],.03);self.assertEqual(info['physical_ticks'],3)
  self.assertLess(reward,0)
  with self.assertRaises(RuntimeError):e.step(np.zeros(7))


class BaseSeedResetContracts(unittest.TestCase):
 def test_explicit_base_seed_forwarded_and_default_stays_zero(self):
  class ResetEnv(LocalEnv):
   def __init__(self):
    super().__init__();self.residual_gain=.2;self.contact_guard=True;self.model_validity_limits=True;self.requests=[]
   def _request(self,command,**kwargs):
    self.requests.append((command,kwargs));return super()._request(command,**kwargs)
  e=ResetEnv();e.reset(seed=42,options={'base_seed':1001});self.assertEqual(e.requests[-1][1]['base_seed'],1001)
  e.reset(seed=43);self.assertEqual(e.requests[-1][1]['base_seed'],0)
 def test_seed_pool_reproducible_and_reaches_multiple_seeds(self):
  a=LocalEnv();b=LocalEnv();a.base_seed_pool=b.base_seed_pool=[11,17,23]
  def sequence(env):
   return [env.reset(seed=42 if i==0 else None)[1].get('base_seed') for i in range(24)]
  actual=sequence(a);self.assertEqual(actual,sequence(b));self.assertEqual(set(actual),{11,17,23})
 def test_explicit_override_does_not_advance_pool_rng(self):
  e=LocalEnv();e.base_seed_pool=[11,17,23];e.reset(seed=42)
  state=copy.deepcopy(e.np_random.bit_generator.state)
  _,info=e.reset(options={'base_seed':1001})
  self.assertEqual(info.get('base_seed'),1001);self.assertEqual(e.np_random.bit_generator.state,state)
 def test_default_seed_is_logged_in_reset_and_transition(self):
  e=LocalEnv();_,reset_info=e.reset(seed=42)
  _,_,_,_,info=e.step(np.zeros(7))
  self.assertEqual(reset_info.get('base_seed'),0);self.assertEqual(info.get('base_seed'),0)
  self.assertEqual(json.loads(e.trace.getvalue())['base_seed'],0)
 def test_explicit_numpy_seed_is_logged_as_plain_integer(self):
  e=LocalEnv();_,reset_info=e.reset(options={'base_seed':np.int64(1001)})
  _,_,_,_,info=e.step(np.zeros(7))
  self.assertEqual(reset_info.get('base_seed'),1001);self.assertEqual(info.get('base_seed'),1001)
  self.assertEqual(json.loads(e.trace.getvalue())['base_seed'],1001)
 def test_invalid_explicit_seed_rejected(self):
  for value in [True,False,np.bool_(True),-1,1.5,'1',None]:
   with self.subTest(value=value),self.assertRaises(ValueError):LocalEnv().reset(options={'base_seed':value})
 def test_seed_pool_validates_before_assignment(self):
  e=LocalEnv();e.base_seed_pool=[11,17]
  for pool in [[],[1,1],[True],[np.bool_(True)],[-1],[1.5],['1'],'12',2,{1,2}]:
   with self.subTest(pool=pool),self.assertRaises(ValueError):e.base_seed_pool=pool
  _,info=e.reset(seed=42);self.assertIn(info.get('base_seed'),[11,17])
 def test_pool_is_copied_and_can_be_disabled(self):
  e=LocalEnv();pool=[11];e.base_seed_pool=pool;pool[0]=99
  self.assertEqual(e.reset()[1].get('base_seed'),11)
  e.base_seed_pool=None;self.assertEqual(e.reset()[1].get('base_seed'),0)

class SubstepTerminalContracts(unittest.TestCase):
 def test_fractional_tick_terminal_has_real_elapsed_time(self):
  class Limited(LocalEnv):
   def _request(self,command,**kwargs):
    r=super()._request(command,**kwargs);r['rows']=r['rows'][:1]
    r['rows'][0]['sim_time']=.500375;r['metrics']=r['rows'][0]
    r['model_limit']='pad_compression';return r
  e=Limited();obs,reward,term,trunc,info=e.step(np.zeros(7))
  self.assertTrue(term);self.assertFalse(trunc)
  self.assertAlmostEqual(info['sim_seconds'],.000375)
  self.assertTrue(np.isfinite(obs).all());self.assertEqual(info['reward_terms']['model_limit'],-5.)

if __name__=='__main__':unittest.main()
