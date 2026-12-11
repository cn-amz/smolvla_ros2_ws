"""CPU-only persistence test; Pendulum data is not robot training evidence."""
import sys,tempfile,unittest
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from banana_residual.checkpoint import save_bundle
import banana_residual.checkpoint as checkpoint

class CheckpointTest(unittest.TestCase):
 def test_resume_keeps_optimizer_normalization_and_global_step(self):
  torch.set_num_threads(1)
  first=VecNormalize(DummyVecEnv([lambda:gym.make('Pendulum-v1')]),norm_reward=False)
  second=DummyVecEnv([lambda:gym.make('Pendulum-v1')]);restored_vec=None
  try:
   model=PPO('MlpPolicy',first,n_steps=16,batch_size=8,n_epochs=1,seed=42,device='cpu');model.learn(16)
   with tempfile.TemporaryDirectory() as t:
    saved=save_bundle(model,first,t,keep_last=None)
    self.assertTrue(callable(getattr(checkpoint,'load_training_bundle',None)), 'resume must validate and restore a policy/statistics pair')
    restored,restored_vec,record=checkpoint.load_training_bundle(PPO,second,t)
    self.assertEqual(restored.num_timesteps,16);self.assertEqual(restored._n_updates,model._n_updates)
    self.assertIsNone(restored._last_obs)
    self.assertTrue(restored_vec.training);self.assertFalse(restored_vec.norm_reward)
    np.testing.assert_array_equal(first.obs_rms.mean,restored_vec.obs_rms.mean)
    self.assertEqual(first.obs_rms.count,restored_vec.obs_rms.count)
    for parameter,state in model.policy.optimizer.state_dict()['state'].items():
     for key,value in state.items():
      torch.testing.assert_close(value,restored.policy.optimizer.state_dict()['state'][parameter][key],rtol=0,atol=0)
    restored.learn(total_timesteps=16,reset_num_timesteps=False)
    self.assertEqual(restored.num_timesteps,32)
    save_bundle(restored,restored_vec,t,keep_last=None)
    self.assertTrue(Path(saved['model']).exists());self.assertTrue(Path(saved['normalization']).exists())
    data=Path(record['normalization']);data.write_bytes(data.read_bytes()+b'corrupt')
    with self.assertRaisesRegex(ValueError,'hash'):
     checkpoint.read_bundle(t,timesteps=16)
  finally:
   first.close()
   if restored_vec is not None:restored_vec.close()
   else:second.close()
 def test_updated_policy_optimizer_and_normalization_roundtrip(self):
  torch.set_num_threads(1)
  v=VecNormalize(DummyVecEnv([lambda:gym.make('Pendulum-v1')]),norm_reward=False)
  try:
   m=PPO('MlpPolicy',v,n_steps=16,batch_size=8,n_epochs=1,seed=0,device='cpu');m.learn(16)
   v.training=False;o=v.reset();expected=m.predict(o,deterministic=True)[0]
   with tempfile.TemporaryDirectory() as t:
    files=save_bundle(m,v,Path(t));restored=PPO.load(files['model'],device='cpu');normal=VecNormalize.load(files['normalization'],v.venv)
    np.testing.assert_array_equal(restored.predict(o,deterministic=True)[0],expected)
    np.testing.assert_array_equal(normal.obs_rms.mean,v.obs_rms.mean);np.testing.assert_array_equal(normal.obs_rms.var,v.obs_rms.var)
    self.assertEqual(normal.obs_rms.count,v.obs_rms.count);self.assertTrue(restored.policy.optimizer.state_dict()['state'])
  finally:v.close()

if __name__=='__main__':unittest.main()
