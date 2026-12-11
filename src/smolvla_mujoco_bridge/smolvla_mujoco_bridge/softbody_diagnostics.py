"""Offline qualification guard: catch MuJoCo resets as well as inversion."""
import mujoco
import numpy as np
from .softbody_mesh import signed_volumes


def checked_step(model, data, elements):
    """Advance a single-flex fixture once, aborting on any numerical warning.

    MuJoCo can reset the state on huge acceleration, leaving finite qpos and
    positive volumes. A warning or time reset must still fail qualification.
    """
    if model.nflex != 1:
        raise ValueError('material guard expects a single-flex fixture')
    before = float(data.time)
    mujoco.mj_step(model, data)
    if np.any(data.warning.number):
        raise RuntimeError(f'MuJoCo numerical warning: {data.warning.number.tolist()}')
    if not np.isclose(data.time, before + model.opt.timestep, rtol=1e-10, atol=1e-12):
        raise RuntimeError('MuJoCo time reset or incorrect time increment')
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise RuntimeError('nonfinite softbody state')
    # mj_step position-dependent outputs precede integration. Update them before
    # checking element inversion at the newly integrated state.
    mujoco.mj_forward(model, data)
    if np.any(data.warning.number) or not np.isfinite(data.qacc).all():
        raise RuntimeError('invalid post-step acceleration')
    volumes = signed_volumes(data.flexvert_xpos, elements)
    if not np.isfinite(volumes).all() or np.any(volumes <= 0):
        raise RuntimeError(f'inverted/nonfinite tetrahedron: min_volume={volumes.min():.6g}')
    return volumes
