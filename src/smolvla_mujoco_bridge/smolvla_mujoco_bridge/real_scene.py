"""Bridge-only appearance/layout approximation of session_20260730_192712.

Image landmarks are manually estimated, not measured object poses. Intersect
calibrated external-camera rays with the existing table plane in metres.
"""
import numpy as np


def apply_recorded_layout(env):
    import mujoco
    model, data = env.model, env.data
    camera = model.camera("external_rgb_camera").id
    mujoco.mj_forward(model, data)
    rotation = data.cam_xmat[camera].reshape(3, 3)
    origin = data.cam_xpos[camera].copy()

    def on_table(u, v):
        # Intrinsics from external_20260729; OpenCV -> MuJoCo camera basis.
        ray = rotation @ np.array([(u - 331.296914) / 589.757442,
                                   -(v - 246.225932) / 590.342296, -1.0])
        distance = (0.615 - origin[2]) / ray[2]
        if distance <= 0 or not np.isfinite(distance):
            raise ValueError("recorded layout requires a camera facing the table")
        return origin + distance * ray

    paper = on_table(280, 84)
    banana = on_table(275, 240)
    floor = model.geom("bin_floor").id
    model.geom_pos[floor] = [paper[0], paper[1], 0.6155]
    model.geom_size[floor] = [0.105, 0.1485, 0.0005]
    for suffix in ("n", "s", "e", "w"):
        gid = model.geom("bin_wall_" + suffix).id
        model.geom_contype[gid] = model.geom_conaffinity[gid] = 0
        model.geom_rgba[gid, 3] = 0
        model.geom_matid[gid] = -1
    jid = model.joint("banana_free").id
    address = int(model.jnt_qposadr[jid])
    model.qpos0[address:address + 2] = banana[:2]
    axis = on_table(322, 280) - on_table(237, 193)
    yaw = np.arctan2(axis[1], axis[0])
    model.qpos0[address + 3:address + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    model.mat_rgba[model.material("table_brown").id] = [.65, .60, .48, 1]
    model.mat_rgba[model.material("fruit_banana").id] = [.78, .66, .16, 1]
    # Bend in the tabletop plane rather than vertically: each visible capsule
    # is also its own collision shape, preserving full collision coverage.
    points = np.array([[-.080, 0, .008], [-.026, -.026, .008],
                       [.030, -.026, .008], [.082, 0, .008]])
    for index, name in enumerate(("banana_left", "banana_middle", "banana_right")):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) < 0:
            continue  # YCB has pre-aligned visual/convex meshes, not capsules.
        gid = model.geom(name).id
        start, end = points[index:index + 2]
        direction = end - start
        length = np.linalg.norm(direction)
        direction /= length
        model.geom_pos[gid] = (start + end) / 2
        model.geom_size[gid, 1] = length / 2
        quat = np.array([1 + direction[2], -direction[1], direction[0], 0])
        model.geom_quat[gid] = quat / np.linalg.norm(quat)
    model.light_castshadow[:] = 0
    model.light_diffuse[:] = [.25, .25, .25]
    model.vis.headlight.ambient[:] = [.35, .35, .35]
    model.vis.headlight.diffuse[:] = [.35, .35, .35]
    wrist = model.camera("d435i_rgb_camera").id
    model.cam_fovy[wrist] = np.degrees(2 * np.arctan(480 / (2 * 606.418579)))
    return {"reference": "session_20260730_192712", "paper_xy": paper[:2].tolist(),
            "banana_xy": banana[:2].tolist(), "approximate": True}
