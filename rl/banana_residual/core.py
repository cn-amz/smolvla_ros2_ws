"""Pure residual bounds and privileged lift-and-hold task state."""
import numpy as np
SCALE=np.array([.02]*6+[.10],dtype=np.float32)

def residual_scale(gain=1., arm_multiplier=1.):
 """Bounded, nonaccumulating joint offsets; gripper range is unchanged."""
 for name,value,low,high in [('gain',gain,0.,1.),('arm_multiplier',arm_multiplier,0.,20.)]:
  if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)) or not np.isfinite(value) or not low<value<=high:
   raise ValueError(f'{name} must be finite and in ({low},{high}]')
 scale=SCALE*gain
 scale[:6]*=arm_multiplier
 return scale

# Experimental training validity envelope, NOT calibrated material failure.
# Normal successful reference: banana >= .68, pads >= .063.
MODEL_VOLUME_LIMITS = (.5, .03, .03)
# Same envelope measured as det F of the 8-node trilinear map (physics
# volume_measure='trilinear'). The pad .03 above was calibrated on sliver
# collision tetrahedra (quality ~1e-3) whose discrete J reads ~.02 while the
# material is only ~10% compressed (2026-09-27 root cause). On det F every
# flex uses J0=.5, the point where the uncalibrated elastic model hands over to
# the experimental compression barrier. Still NOT a calibrated failure strain.
TRILINEAR_MODEL_VOLUME_LIMITS = (.5, .5, .5)
VOLUME_LIMITS = dict(tetra=MODEL_VOLUME_LIMITS, trilinear=TRILINEAR_MODEL_VOLUME_LIMITS)

def model_limit_reason(volume_ratios,limits=MODEL_VOLUME_LIMITS):
 ratios=np.asarray(volume_ratios,dtype=float)
 if ratios.shape!=(3,) or not np.isfinite(ratios).all() or np.any(ratios<=0):
  raise ValueError('positive finite banana/left/right volume ratios required')
 if ratios[0]<limits[0]:return 'banana_compression'
 if np.any(ratios[1:]<limits[1:]):return 'pad_compression'
 return None

class ResidualLimiter:
 def __init__(self,scale=SCALE):
  self.scale=np.asarray(scale,np.float32)
  if self.scale.shape!=(7,) or not np.isfinite(self.scale).all() or np.any(self.scale<=0):raise ValueError("positive finite residual scale required")
  self.reset()
 def reset(self):self.previous=np.zeros(7,np.float32)
 def apply(self,base,action):
  base=np.asarray(base,np.float32);action=np.asarray(action,np.float32)
  if base.shape!=(5,7) or action.shape!=(7,) or not np.isfinite(base).all() or not np.isfinite(action).all():raise ValueError('finite base[5,7] and residual[7] required')
  target=np.clip(action,-1,1)*self.scale
  rows=[]
  for _ in range(5):
   self.previous=self.previous+np.clip(target-self.previous,-self.scale/5,self.scale/5)
   rows.append(self.previous.copy())
  residual=np.array(rows);combined=base+residual;combined[:,6]=np.clip(combined[:,6],0,1)
  return combined,residual

class LiftTask:
 def __init__(self):self.hold_ticks=0;self.ever_lifted=False;self.success=False;self.dropped=False
 def advance(self,m):
  held=m['banana_bottom_clearance_m']>=.03 and m['banana_table_contacts']==0 and all(m['pad_banana_contacts'][k]>0 for k in ['left_pad','right_pad'])
  self.hold_ticks=self.hold_ticks+1 if held else 0
  if self.hold_ticks>=20:self.ever_lifted=True
  new_success=self.hold_ticks>=200 and not self.success
  self.success=self.success or new_success
  new_drop=self.ever_lifted and not self.success and m['banana_table_contacts']>0 and not self.dropped
  self.dropped=self.dropped or new_drop
  return dict(success=self.success,new_success=new_success,dropped=self.dropped,new_drop=new_drop)
 @staticmethod
 def potential(m):
  distance=np.linalg.norm(m['banana_minus_pad_midpoint_world'])
  return float(-min(distance/.3,1)+2*np.clip(m['banana_bottom_clearance_m']/.03,0,1))
