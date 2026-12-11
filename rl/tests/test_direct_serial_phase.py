"""A single backend is a phase, never a complete paired verification."""
from pathlib import Path
import importlib
import json
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'rl')]


class SerialPhaseTests(unittest.TestCase):
    def setUp(self):
        self.module=importlib.import_module('verify_direct_closed_loop')
        self.assertTrue(callable(getattr(self.module,'phase_complete',None)),
                        'Single-backend execution needs a separate phase completion gate')
        self.rows=[{'seed':101,'method':'original-trt','outcome':'timeout'}]

    def test_complete_single_backend_phase_passes_only_phase_gate(self):
        self.assertTrue(self.module.phase_complete(self.rows,[101],'original-trt'))
        rows=[{**self.rows[0],'shadow_max_abs_raw':0.,'shadow_comparisons':0}]
        self.assertFalse(self.module.closed_loop_gate(rows,[101])['passed'])

    def test_missing_duplicate_or_physics_failure_phase_fails(self):
        self.assertFalse(self.module.phase_complete([], [101], 'original-trt'))
        self.assertFalse(self.module.phase_complete(self.rows*2,[101],'original-trt'))
        self.rows[0]['outcome']='physics_error'
        self.assertFalse(self.module.phase_complete(self.rows,[101],'original-trt'))

    def test_unknown_backend_and_unpaired_shadow_refused(self):
        with self.assertRaises(ValueError): self.module.phase_requirements('both',None)
        with self.assertRaises(ValueError): self.module.phase_requirements('pytorch',None)
        self.assertEqual(self.module.phase_requirements('trt',None),'original-trt')

    def test_json_roundtrip_protocol_matches_tuple_seeds(self):
        config={'physical_J_limits':[.5,.5,.5]}
        protocol=json.loads(json.dumps({'seeds':(101,102),'phase':'original-trt',
                                        'config':config,'checkpoint_sha256':'weight'}))
        self.assertTrue(self.module.trt_protocol_matches(protocol,(101,102),config,'weight'))
        self.assertFalse(self.module.trt_protocol_matches({**protocol,'seeds':[101,103]},
                                                         (101,102),config,'weight'))

    def test_resource_guard_binds_worker_and_full_observation(self):
        phase=ROOT/'docs/example-trt'
        offline=ROOT/'docs/example-offline'
        record={'verification_pid':12345}
        result={'status':'passed','error':None,'owned_pid':12345,'returncode':0,
                'post_worker_exit_observation_s':60.1,
                'post_worker_exit_observation_complete':True,
                'owned_process_group_gone':True,'post_worker_exit_observation_errors':[],
                'owned_descendants_gone':True,'remaining_owned_descendant_pids':[]}
        launch={'argv':[str(ROOT/'.venv-dataset/bin/python'),'-u',
                        str(ROOT/'scripts/verify_direct_closed_loop.py'),
                        '--phase','trt','--output',str(phase),'--offline-evidence',str(offline),
                        '--seeds','101','102']}
        gate=self.module.trt_resource_gate
        self.assertTrue(gate(result,launch,record,phase,(101,102),offline))
        for changed in [{'status':'failed'},{'owned_pid':777},
                        {'post_worker_exit_observation_s':10},
                        {'owned_descendants_gone':False},
                        {'post_worker_exit_observation_errors':['Xid120']}]:
            self.assertFalse(gate({**result,**changed},launch,record,phase,(101,102),offline))
        other={'argv':[v if v!='trt' else 'pytorch' for v in launch['argv']]}
        self.assertFalse(gate(result,other,record,phase,(101,102),offline))


if __name__ == '__main__': unittest.main()
