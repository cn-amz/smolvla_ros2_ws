"""Milestone packaging uses the matching verified normalizer; no robot/GPU."""
import json,sys,tempfile,unittest
from pathlib import Path
import torch,gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from banana_residual.checkpoint import save_bundle

class LearningCurveTests(unittest.TestCase):
 def test_training_outcomes_remain_separate_and_append_only(self):
  from banana_residual.learning_curve import record_training_episode
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'episodes.jsonl'
   info=dict(base_seed=4,episode_id=12,is_success=False,dropped=False,model_limit='pad_compression',sim_seconds=8.,episode=dict(r=-4.5,l=160,t=20.))
   record_training_episode(path,info,512)
   record_training_episode(path,dict(info,model_limit=None,episode_id=13,sim_seconds=30.),1024)
   rows=[json.loads(s) for s in path.read_text().splitlines()]
   self.assertEqual([r['outcome'] for r in rows],['model_limit','timeout'])
   self.assertEqual([r['training_step'] for r in rows],[512,1024])
   self.assertEqual(rows[0]['return_sum'],-4.5)
 def test_milestone_preserves_early_model_and_statistics_after_resume(self):
  from banana_residual.learning_curve import prepare_milestone
  torch.set_num_threads(1)
  env=VecNormalize(DummyVecEnv([lambda:gym.make('Pendulum-v1')]),norm_reward=False)
  try:
   with tempfile.TemporaryDirectory() as folder:
    root=Path(folder);first=root/'first';later=root/'later';first.mkdir();later.mkdir()
    cfg={'total_timesteps':32,'seed':42}
    for p in (first,later):(p/'config.json').write_text(json.dumps(cfg))
    (first/'run-options.json').write_text(json.dumps(dict(resume_from=None)))
    (later/'run-options.json').write_text(json.dumps(dict(resume_from=str(first))))
    model=PPO('MlpPolicy',env,n_steps=16,batch_size=8,n_epochs=1,seed=42,device='cpu');model.learn(16)
    record=save_bundle(model,env,first,keep_last=None)
    model.learn(16,reset_num_timesteps=False);save_bundle(model,env,later,keep_last=None)
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
    from run_residual_learning_curve import evaluation_training_directory
    with self.assertRaisesRegex(ValueError,'budget'):evaluation_training_directory(first,cfg)
    self.assertEqual(evaluation_training_directory(later,cfg),later.resolve())
    target=root/'milestone16';prepared=prepare_milestone(later,16,target)
    self.assertEqual(prepared['num_timesteps'],16)
    self.assertEqual((target/'ppo_final.zip').read_bytes(),Path(record['model']).read_bytes())
    self.assertEqual((target/'vecnormalize.pkl').read_bytes(),Path(record['normalization']).read_bytes())
    with self.assertRaises(FileExistsError):prepare_milestone(later,16,target)
    with self.assertRaises(FileNotFoundError):prepare_milestone(later,8,root/'missing')
    # Following a resume chain must never silently mix different configs.
    (first/'config.json').write_text(json.dumps(dict(cfg,seed=43)))
    with self.assertRaisesRegex(ValueError,'config'):prepare_milestone(later,16,root/'mixed')
  finally:env.close()
