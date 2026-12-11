"""Volumetric MuJoCo materials, independent of the legacy rigid fruit env.

This module is experimental: passing structural tests is not a grasp or
real-time qualification. Never attach a banana node to the gripper.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .softbody_mesh import lumped_masses, validate_material, validate_mesh

ASSETS = Path(__file__).parent / 'assets/softbody'


def load_asset(name):
    if name not in ('banana', 'pad'):
        raise ValueError('soft asset must be banana or pad')
    path = ASSETS / f'{name}.npz'
    manifest = json.loads((ASSETS / 'manifest.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]['asset_sha256']:
        raise ValueError('soft asset checksum mismatch')
    with np.load(path, allow_pickle=False) as loaded:
        result = {key: loaded[key].copy() for key in loaded.files}
    validate_mesh(result['points'], result['elements'])
    return result


def load_materials(path=None):
    config = json.loads(Path(path or ASSETS / 'materials.json').read_text())
    for name in ('banana', 'pad'):
        config[name] = validate_material(config[name])
    dt = config['timestep_s']
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('timestep must be finite and positive')
    return config


def numbers(values):
    return ' '.join(str(v) for v in np.asarray(values).ravel())


def add_volume(root, parent, name, asset, material, *, pins=()):
    """Explicit nodal masses, with optional installation pins on parent body.

    Returns pinned mass for caller accounting. Parent must be a named body if
    pins exist. Pinned node positions stay in the parent's local coordinate frame.
    """
    validate_material(material)
    points, elements = asset['points'], asset['elements']
    masses = lumped_masses(points, elements, material['mass'])
    pin_set = set(map(int, pins))
    if any(i < 0 or i >= len(points) for i in pin_set):
        raise ValueError('pin out of range')
    if pin_set and not parent.get('name'):
        raise ValueError('pinned material requires named parent body')
    bodies, vertices = [], []
    for i, (point, mass) in enumerate(zip(points, masses)):
        if i in pin_set:
            bodies.append(parent.get('name'))
            vertices.append(point)
            continue
        body_name = f'{name}_node_{i}'
        body = ET.SubElement(parent, 'body', name=body_name, pos=numbers(point))
        ET.SubElement(body, 'inertial', pos='0 0 0', mass=str(mass),
                      diaginertia=numbers([mass * 1e-6] * 3))
        for axis in np.eye(3):
            ET.SubElement(body, 'joint', type='slide', axis=numbers(axis),
                          limited='false', damping='0', armature='0', stiffness='0')
        bodies.append(body_name)
        vertices.append([0., 0., 0.])
    deformable = root.find('deformable')
    if deformable is None:
        deformable = ET.SubElement(root, 'deformable')
    flex = ET.SubElement(deformable, 'flex', name=name, dim='3', radius='0',
                         body=' '.join(bodies), vertex=numbers(vertices),
                         element=numbers(elements), rgba='.8 .7 .15 1' if name == 'banana' else '.90 .91 .94 1')
    ET.SubElement(flex, 'elasticity', young=str(material['young']),
                  poisson=str(material['poisson']), damping=str(material['damping']))
    ET.SubElement(flex, 'contact', contype='1', conaffinity='1', condim='4',
                  friction=f"{material['friction']} .001 .001", solref='.002 1',
                  solimp='.95 .99 .001', selfcollide='auto', internal='false')
    return float(masses[list(pin_set)].sum())


def add_interpolated_volume(root, parent, name, asset, material, *, rear_pinned=False, control_pins=None):
    """Keep concave tetra geometry; use 8 native trilinear control nodes.

    Native interpolated flex does not support self-collision. This model is for
    small strain, not folded-over fruit; callers must monitor element inversion.
    Return control points and volume-weighted masses for compiled mass assignment.
    """
    validate_material(material)
    points = asset['points']
    validate_mesh(points, asset['elements'])
    low, high = points.min(axis=0), points.max(axis=0)
    if np.any(high <= low):
        raise ValueError('interpolation box has zero extent')
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    t = (points - low) / (high - low)
    weights = np.prod(np.where(corners[None], t[:, None], 1 - t[:, None]), axis=2)
    masses = weights.T @ lumped_masses(points, asset['elements'], material['mass'])
    flex = ET.SubElement(parent, 'flexcomp', name=name, type='direct', dof='trilinear',
                         dim='3', radius='0', point=numbers(points), element=numbers(asset['elements']),
                         mass=str(material['mass']), rgba='.8 .7 .15 1' if name == 'banana' else '.90 .91 .94 1')
    ET.SubElement(flex, 'elasticity', young=str(material['young']),
                  poisson=str(material['poisson']), damping=str(material['damping']))
    ET.SubElement(flex, 'contact', contype='1', conaffinity='1', condim='4',
                  friction=f"{material['friction']} .001 .001", solref='.002 1',
                  solimp='.95 .99 .001', selfcollide='none', internal='false')
    pins = [4, 5, 6, 7] if rear_pinned else []
    if control_pins is not None:
        pins = list(control_pins)
    if any(not isinstance(i, (int, np.integer)) or i < 0 or i > 7 for i in pins):
        raise ValueError('control pin indices must be integers in [0, 7]')
    if pins:
        ET.SubElement(flex, 'pin', id=numbers(pins))
    return low + corners * (high - low), masses


def build_material_model(name, material=None, *, gravity=False, timestep=None,
                         representation='full', compression_fixture=False):
    """Single-material offline fixture, no policy/ROS/hardware involved."""
    if representation not in ('full', 'trilinear'):
        raise ValueError('representation must be full or trilinear')
    asset, config = load_asset(name), load_materials()
    material = config[name] if material is None else validate_material(material)
    root = ET.Element('mujoco', model=f'soft_{name}_qualification')
    dt = config['timestep_s'] if timestep is None else timestep
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('invalid timestep')
    integrator = 'discrete' if hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE') else 'implicitfast'
    ET.SubElement(root, 'option', timestep=str(dt), integrator=integrator,
                  jacobian='sparse', solver='Newton', iterations='50',
                  gravity='0 0 -9.81' if gravity else '0 0 0')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'geom', name='table', type='plane', size='1 1 .01',
                  friction='.8 .001 .001', solref='.002 1', solimp='.95 .99 .001')
    pos_z = .001 - asset['points'][:, 2].min() if name == 'banana' else .05
    parent = ET.SubElement(world, 'body', name='material_mount', pos=f'0 0 {pos_z}')
    if representation == 'full':
        pins = asset['pins'] if name == 'pad' else ()
        pinned_mass = add_volume(root, parent, name, asset, material, pins=pins)
        masses = lumped_masses(asset['points'], asset['elements'], material['mass'])
        pin_points = asset['points'][list(pins)]
        pin_masses = masses[list(pins)]
    else:
        controls, control_masses = add_interpolated_volume(
            root, parent, name, asset, material, rear_pinned=name == 'pad')
        pin_points, pin_masses = controls[4:], control_masses[4:]
        pinned_mass = float(pin_masses.sum()) if name == 'pad' else 0
    if pinned_mass:
        com = np.average(pin_points, weights=pin_masses, axis=0)
        ET.SubElement(parent, 'inertial', mass=str(pinned_mass), pos=numbers(com),
                      diaginertia='1e-8 1e-8 1e-8')
    if compression_fixture:
        if gravity:
            raise ValueError('compression fixture requires gravity disabled')
        table = world.find("geom[@name='table']")
        table.set('contype', '0')
        table.set('conaffinity', '0')
        # Build from original flexcomp, never round-trip a compiled interpolated
        # flex: MuJoCo 3.6 XML export loses local offsets of pinned control nodes.
        axis = 1 if name == 'banana' else 0
        low, high = asset['points'].min(axis=0), asset['points'].max(axis=0)
        for side in range(2 if name == 'banana' else 1):
            pos = (low + high) / 2 + [0, 0, pos_z]
            pos[axis] = low[axis] - .0005 if side == 0 else high[axis] + .0005
            size = np.full(3, .2)
            size[axis] = .0005
            plate = ET.SubElement(world, 'body', name=f'compression_plate_{side}',
                                  mocap='true', pos=numbers(pos))
            ET.SubElement(plate, 'geom', name=f'compression_plate_{side}',
                          type='box', size=numbers(size), friction='0 0 0',
                          priority='3', condim='1', solref='.002 1', solimp='.95 .99 .001')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    if representation == 'trilinear':
        for i, body in enumerate(model.flex_nodebodyid):
            if name == 'pad' and i >= 4:
                continue
            model.body_inertia[body] *= control_masses[i] / model.body_mass[body]
            model.body_mass[body] = control_masses[i]
        mujoco.mj_setConst(model, mujoco.MjData(model))
    return model
