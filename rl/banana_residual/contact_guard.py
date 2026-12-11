"""Simulation-only gripper unloading from privileged pad volume measurements.

This is a controller, not a material change or proof against inversion. It may
modify the base action too; commanded/executed actions must both be recorded.
Thresholds are experimental and specific to the current soft-pad model.
"""
import numpy as np

class ContactGuard:
    def __init__(self, protocol='legacy', volume_measure='tetra'):
        if protocol not in ('legacy', 'trilinear_v1'):
            raise ValueError('contact_guard_protocol must be legacy or trilinear_v1')
        if protocol == 'trilinear_v1' and volume_measure != 'trilinear':
            raise ValueError('trilinear_v1 contact guard requires trilinear volume measure')
        self.protocol = protocol
        self.reset()

    def reset(self):
        self.active = False

    def apply(self, action, gripper_actual, volume_ratios):
        result = np.asarray(action, dtype=float).copy()
        ratios = np.asarray(volume_ratios, dtype=float)
        if (result.shape != (7,) or ratios.shape != (3,)
                or not np.isfinite(result).all() or not np.isfinite(ratios).all()
                or not np.isfinite(gripper_actual) or np.any(ratios <= 0)):
            raise ValueError('finite action and positive banana/left/right volume ratios required')
        pad_min = float(min(ratios[1:]))
        if self.protocol == 'trilinear_v1':
            # Physical termination remains J < .5 for banana and both pads.
            # This 100 Hz feedback margin is not a guarantee against crossing it.
            compression = float(min(ratios))
            if compression < .60:
                self.active = True
            elif compression > .70:
                self.active = False
            lead = float(np.clip((compression - .62) * .5, -.04, -.01))
        else:
            if pad_min < .05 or (ratios[0] < .6 and pad_min < .35):
                self.active = True
            elif pad_min > .10 and ratios[0] > .7:
                self.active = False
            lead = float(np.clip((pad_min - .07) * .5, -.04, -.01))
        requested = float(result[6])
        if self.active:
            result[6] = min(result[6], max(0., gripper_actual + lead))
        return result, dict(active=self.active, intervened=bool(result[6] != requested),
                            requested_closure=requested, executed_closure=float(result[6]),
                            pad_min_ratio=pad_min)
