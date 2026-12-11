import importlib.util
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('precision_evaluator',ROOT/'scripts/evaluate_residual_ppo.py')
evalmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(evalmod)

def test_single_method_summary_has_no_phantom_remaining_cases():
    rows=[dict(base_seed=1001,method='original',outcome='success'),dict(base_seed=1002,method='original',outcome='infrastructure_error')]
    s=evalmod.summarize(rows,2,methods=('original',))
    assert s['original']['planned']==2
    assert s['original']['completed']==1
    assert s['original']['errors']==1
    assert s['original']['success_rate']==1.
    assert 'reinforced' not in s
    assert s['paired']['completed']==0

import numpy as np
import pytest

def test_formal_evaluation_resolves_guard_protocol_with_matching_volume_measure():
    options=evalmod.environment_protocol(dict(volume_measure='trilinear',gravity_compensation='arm_bias',contact_guard_protocol='trilinear_v1'))
    assert options == dict(volume_measure='trilinear',gravity_compensation='arm_bias',contact_guard_protocol='trilinear_v1',wrist_camera_convention='legacy',arm_residual_multiplier=1.)
    assert evalmod.environment_protocol({})['contact_guard_protocol']=='legacy'
    with pytest.raises(ValueError):evalmod.environment_protocol(dict(contact_guard_protocol='trilinear_v1'))

def test_precision_reference_drift_requires_explicit_diagnostic_and_finite_actions():
    from banana_residual.precision import validate_reference
    ref=np.zeros((50,7));chunk=ref.copy();chunk[0,0]=.367
    with pytest.raises(RuntimeError):validate_reference(chunk,ref,'fp16',False)
    with pytest.raises(RuntimeError):validate_reference(chunk,ref,'fp32',True)
    result=validate_reference(chunk,ref,'fp16',True)
    assert not result['passed'] and result['diagnostic_override']
    chunk[0,0]=np.nan
    with pytest.raises(RuntimeError):validate_reference(chunk,ref,'fp16',True)
