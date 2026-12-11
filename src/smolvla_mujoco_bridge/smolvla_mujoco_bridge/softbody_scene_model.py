"""Compile the full robot with three volumetric flexes, never a rigid fruit proxy."""
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from .softbody_model import add_interpolated_volume, load_asset, load_materials, numbers
from .real_scene import apply_recorded_layout


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quat))
    return matrix.reshape(3, 3)


def _robot_tree(source, calibration):
    """Use existing calibrated transforms, but compile real parent relationships.

    The legacy scene reparents mjModel bodies after compilation. New flexes need
    their complete kinematic tree present when reference geometry is compiled.
    """
    from teleop.sim_mounts import (mount_ag95_at_flange, mount_d435i_aligned_to_park,
                                  configure_external_camera_from_calibration)
    source = Path(source).resolve()
    spec = mujoco.MjSpec.from_file(str(source))
    spec.compiler.meshdir = str(source.parent / spec.compiler.meshdir)
    spec.compiler.texturedir = str(source.parent / spec.compiler.texturedir)
    root = ET.fromstring(spec.to_xml())
    reference = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    reference.body_pos[reference.body('base').id] = [0, 0, .615]
    mount_ag95_at_flange(reference)
    mount_d435i_aligned_to_park(reference)
    data = mujoco.MjData(reference)
    if calibration is not None:
        configure_external_camera_from_calibration(reference, data, str(calibration))
        metadata = apply_recorded_layout(SimpleNamespace(model=reference, data=data))
    else:
        metadata = {'approximate': True, 'reference': 'source XML'}
    # Reparent in XML, not in the compiled model's cached kinematics.
    for name in ('base', 'ag95_base_link', 'd435i'):
        node = root.find(f".//body[@name='{name}']")
        bid = reference.body(name).id
        parent_id = int(reference.body_parentid[bid])
        parent = root.find('worldbody') if parent_id == 0 else root.find(
            f".//body[@name='{reference.body(parent_id).name}']")
        old_parent = next(p for p in root.iter() if node in list(p))
        old_parent.remove(node)
        parent.append(node)
        node.set('pos', numbers(reference.body_pos[bid]))
        node.set('quat', numbers(reference.body_quat[bid]))
    if calibration is not None:
        for name in ('bin_floor', 'bin_wall_n', 'bin_wall_s', 'bin_wall_e', 'bin_wall_w'):
            node = root.find(f".//geom[@name='{name}']")
            gid = reference.geom(name).id
            for attr in ('pos', 'quat', 'size', 'rgba'):
                node.set(attr, numbers(getattr(reference, 'geom_' + attr)[gid]))
            for attr in ('contype', 'conaffinity'):
                node.set(attr, str(getattr(reference, 'geom_' + attr)[gid]))
            if reference.geom_matid[gid] < 0:
                node.attrib.pop('material', None)
        for name in ('external_rgb_camera', 'd435i_rgb_camera'):
            node = root.find(f".//camera[@name='{name}']")
            cid = reference.camera(name).id
            for attr in ('pos', 'quat'):
                node.set(attr, numbers(getattr(reference, 'cam_' + attr)[cid]))
            node.set('fovy', str(reference.cam_fovy[cid]))
        for name in ('table_brown', 'fruit_banana'):
            root.find(f".//material[@name='{name}']").set(
                'rgba', numbers(reference.mat_rgba[reference.material(name).id]))
        for node in root.iter('light'):
            node.set('castshadow', 'false')
            node.set('diffuse', '.25 .25 .25')
        visual = root.find('visual')
        if visual is None:
            visual = ET.SubElement(root, 'visual')
        head = visual.find('headlight')
        if head is None:
            head = ET.SubElement(visual, 'headlight')
        head.set('ambient', '.35 .35 .35')
        head.set('diffuse', '.35 .35 .35')
    address = reference.jnt_qposadr[reference.joint('banana_free').id]
    banana_pose = reference.qpos0[address:address + 7].copy()
    return root, banana_pose, metadata


def _banana_skin(root, asset, controls):
    """Texture follows the same trilinear map as collision vertices, including UV seams."""
    folder = Path(__file__).parent / 'assets/ycb_banana'
    assets = root.find('asset')
    ET.SubElement(assets, 'texture', name='soft_banana_texture', type='2d', file=str(folder / 'texture_map.png'))
    ET.SubElement(assets, 'material', name='soft_banana_material', texture='soft_banana_texture',
                  rgba='1 1 1 1', specular='.1', shininess='.1')
    surface = asset['points'][asset['boundary']].reshape(-1, 3)
    skin = ET.SubElement(assets, 'skin', name='soft_banana_skin', material='soft_banana_material',
                         vertex=numbers(surface), texcoord=numbers(asset['surface_uv']),
                         face=numbers(np.arange(len(surface)).reshape(-1, 3)), group='2')
    low, high = controls.min(axis=0), controls.max(axis=0)
    t = (surface - low) / (high - low)
    for i, corner in enumerate(np.ndindex(2, 2, 2)):
        weights = np.prod(np.where(corner, t, 1 - t), axis=1)
        ids = np.flatnonzero(weights > 0)
        ET.SubElement(skin, 'bone', body='banana_' + '_'.join(map(str, corner)),
                      bindpos=numbers(controls[i]), bindquat='1 0 0 0',
                      vertid=numbers(ids), vertweight=numbers(weights[ids]))


def _world_pad_controls(root, pad):
    """Free nodes live in world; only the rear face is bound to dynamic fingers.

    MuJoCo 3.13's centered-node passive-force fast path omits ancestor DOFs.
    World-parented nodes avoid that path's moving-parent assumption. Pinning
    directly to the joint-bearing finger also keeps the implicit operator's
    full Jacobian path (jointless moving pad frames are misclassified as fixed).
    """
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding='unicode'))
    reference = spec.compile()
    data = mujoco.MjData(reference)
    mujoco.mj_forward(reference, data)
    expanded = ET.fromstring(spec.to_xml())
    world = expanded.find('worldbody')
    low, high = pad['points'].min(axis=0), pad['points'].max(axis=0)
    controls = low + np.array(list(np.ndindex(2, 2, 2))) * (high - low)
    for side in ('left', 'right'):
        flex = expanded.find(f".//flex[@name='{side}_pad']")
        names = flex.get('node').split()
        offsets = np.zeros((8, 3))
        frame = reference.body(f'ag95_{side}_finger_pad').id
        finger_name = f'ag95_{side}_finger'
        finger = reference.body(finger_name).id
        for i, name in enumerate(names):
            position = data.xpos[frame] + data.xmat[frame].reshape(3, 3) @ controls[i]
            if i >= 4:
                names[i] = finger_name
                offsets[i] = data.xmat[finger].reshape(3, 3).T @ (position - data.xpos[finger])
            else:
                body = expanded.find(f".//body[@name='{name}']")
                parent = next(p for p in expanded.iter() if body in list(p))
                parent.remove(body)
                world.append(body)
                body.set('pos', numbers(position))
                body.set('quat', '1 0 0 0')
                for joint, axis in zip(body.findall('joint'), np.eye(3)):
                    joint.set('axis', numbers(axis))
        flex.set('node', ' '.join(names))
        flex.set('nodecoord', numbers(offsets))
    return expanded


def filter_pad_mount_contacts(model):
    """Exclude only the two overlapping installation surfaces per pad.

    New bits are used only by pads, preserving every pre-existing rigid pair.
    Banana, table, opposing metal fingers and opposing pad remain collidable.
    """
    left, right = 4, 8
    active = ((model.geom_contype & 1) != 0) | ((model.geom_conaffinity & 1) != 0)
    model.geom_conaffinity[active] |= left | right
    for side, bit, other in (('left', left, right), ('right', right, left)):
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, side+'_pad')
        model.flex_contype[fid] = bit
        model.flex_conaffinity[fid] = other
        for part in ('finger', 'inner'):
            gid = model.geom(f'ag95_{side}_{part}_collision').id
            model.geom_conaffinity[gid] &= ~bit
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, 'banana')
    model.flex_conaffinity[fid] |= left | right
    # The broad phase reads body-level summaries, not individual geom masks.
    model.body_contype[:] = 0
    model.body_conaffinity[:] = 0
    np.bitwise_or.at(model.body_contype, model.geom_bodyid, model.geom_contype)
    np.bitwise_or.at(model.body_conaffinity, model.geom_bodyid, model.geom_conaffinity)


def build_soft_robot_model(source, *, calibration=None, pad_sliding_friction=.8, pad_internal_contact_filter=True):
    if not hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE'):
        raise RuntimeError('ycb_soft requires MuJoCo 3.13; use the .venv-mujoco313 bridge runtime')
    if not np.isfinite(pad_sliding_friction) or pad_sliding_friction < 0:
        raise ValueError('pad friction must be finite and nonnegative')
    root, pose, metadata = _robot_tree(source, calibration)
    option = root.find('option')
    if option is None:
        option = ET.SubElement(root, 'option')
    option.attrib.update(timestep='.001', integrator='discrete', solver='CG',
                         cone='elliptic', impratio='10', jacobian='sparse', iterations='50')
    key = root.find('keyframe')
    if key is not None:
        root.remove(key)  # old qpos vectors have the wrong DOF count
    contact = root.find('contact')
    if contact is not None:
        for node in list(contact):
            if 'banana' in (node.get('body1'), node.get('body2')):
                contact.remove(node)
    for name in ('ag95_left_inner_link_closure', 'ag95_right_inner_link_closure'):
        root.find(f".//connect[@name='{name}']").set('active', 'false')
    actuator = root.find(".//general[@name='gripper_fingers']")
    actuator.set('biastype', 'affine')
    actuator.set('forcerange', '-2 2')
    for node in root.iter('joint'):
        if node.get('name', '').startswith('ag95_'):
            node.set('solreflimit', '.004 1')
            node.set('solimplimit', '.9 .95 .001')
    banana, pad = load_asset('banana'), load_asset('pad')
    materials = load_materials()
    materials['pad']['friction'] = float(pad_sliding_friction)
    rotation = _rotation(pose[3:])
    banana['points'] = banana['points'] @ rotation.T
    # Place the actual soft boundary 1 mm above the tabletop.
    pose[2] = .616 - banana['points'][:, 2].min()
    banana['points'] += pose[:3]
    body = root.find(".//body[@name='banana']")
    body.clear()
    body.set('name', 'banana_frame')
    controls, masses = add_interpolated_volume(root, body, 'banana', banana, materials['banana'])
    body.find('flexcomp').set('rgba', '1 1 1 0')
    _banana_skin(root, banana, controls)
    mass_maps = [('banana', masses, set())]
    for side in ('left', 'right'):
        body = root.find(f".//body[@name='ag95_{side}_finger_pad']")
        for node in list(body):
            if node.tag in ('geom', 'inertial'):
                body.remove(node)
        controls, masses = add_interpolated_volume(root, body, side + '_pad', pad, materials['pad'], rear_pinned=True)
        ET.SubElement(body, 'inertial', mass=str(masses[4:].sum()),
                      pos=numbers(np.average(controls[4:], weights=masses[4:], axis=0)), diaginertia='1e-8 1e-8 1e-8')
        mass_maps.append((side + '_pad', masses, set(range(4, 8))))
    root = _world_pad_controls(root, pad)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    for name, masses, pins in mass_maps:
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
        start = model.flex_nodeadr[fid]
        for i, bid in enumerate(model.flex_nodebodyid[start:start + 8]):
            if i not in pins:
                model.body_inertia[bid] *= masses[i] / model.body_mass[bid]
                model.body_mass[bid] = masses[i]
    mujoco.mj_setConst(model, mujoco.MjData(model))
    if pad_internal_contact_filter:
        filter_pad_mount_contacts(model)
    return model, metadata
