"""Prevent mixed protocol/partial evaluation being called an RL improvement."""
import importlib
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'rl'))

def report(outcomes):
    return {'status':'complete','episodes':[{'seed':s,'outcome':o} for s,o in zip([101,102,103],outcomes)]}

class AnalysisContract(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'rl/banana_finetune/analysis.py').exists(),'Analysis gate missing')
        self.m=importlib.import_module('banana_finetune.analysis')

    def test_extra_success_with_increased_model_limit_does_not_expand(self):
        result=self.m.compare([report(['success','timeout','timeout']),report(['timeout']*3),report(['success','success','model_limit'])],[101,102,103])
        self.assertFalse(result['outcome_expansion_gate'])
        self.assertEqual(result['counts']['rl']['success'],2)

    def test_complete_better_rl_pairs_pass_outcome_gate(self):
        result=self.m.compare([report(['success','timeout','timeout']),report(['success','timeout','timeout']),report(['success','success','timeout'])],[101,102,103])
        self.assertTrue(result['outcome_expansion_gate']);self.assertEqual(result['rl_vs_original_success_changes'],{'gained':1,'lost':0})

    def test_duplicate_seed_missing_case_and_failed_status_rejected(self):
        original=report(['success','timeout','timeout'])
        bad=report(['success','success','success']);bad['episodes'][1]['seed']=101
        with self.assertRaises(ValueError):self.m.compare([original,original,bad],[101,102,103])
        bad=report(['success','success','success']);bad['status']='failed'
        with self.assertRaises(ValueError):self.m.compare([original,original,bad],[101,102,103])

    def test_swapped_overlays_or_trained_original_are_rejected(self):
        self.assertTrue(hasattr(self.m,'verify_weights'),'Evaluation overlay identity gate missing')
        bc={'base_checkpoint_sha256':'base','trainable_sha256':'bc-sha','mode':'bc','updates':100}
        rl={'base_checkpoint_sha256':'base','trainable_sha256':'rl-sha','mode':'fpo','updates':100}
        protocols=[{'base_checkpoint_sha256':'base','weights':None},
                   {'base_checkpoint_sha256':'base','weights':'/bc','overlay':bc},
                   {'base_checkpoint_sha256':'base','weights':'/fpo','overlay':rl}]
        self.m.verify_weights(protocols,[bc,rl],['/bc','/fpo'])
        swapped=[protocols[0],{**protocols[1],'overlay':rl},{**protocols[2],'overlay':bc}]
        with self.assertRaises(ValueError):self.m.verify_weights(swapped,[bc,rl],['/bc','/fpo'])
        changed=[{**protocols[0],'weights':'/bc','overlay':bc},*protocols[1:]]
        with self.assertRaises(ValueError):self.m.verify_weights(changed,[bc,rl],['/bc','/fpo'])

if __name__=='__main__':unittest.main()
