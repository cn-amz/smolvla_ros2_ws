"""Reference gate for explicitly labelled simulation precision experiments."""
import numpy as np

def validate_reference(chunk,reference,precision,allow_drift=False,tolerance=.02):
    if precision not in ('fp32','fp16'):raise ValueError('invalid precision')
    if allow_drift and precision!='fp16':raise RuntimeError('diagnostic drift override only allowed for FP16')
    chunk=np.asarray(chunk);reference=np.asarray(reference)
    if chunk.shape!=reference.shape or not np.isfinite(chunk).all() or not np.isfinite(reference).all():
        raise RuntimeError('nonfinite or mismatched reference actions')
    error=float(np.max(np.abs(chunk-reference)));passed=error<=tolerance
    if not passed and not allow_drift:raise RuntimeError(f'base self-test failed: {error} > {tolerance}')
    return dict(passed=passed,max_abs_error=error,tolerance=tolerance,diagnostic_override=bool(not passed and allow_drift))
