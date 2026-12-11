"""Offline contact fixture, NOT an AG95 controller or a policy-ready scene.

Pad targets follow prescribed trajectories. Dynamic mounts can track them with
soft welds; neither mode represents AG95 force limits or proves robot success.
"""
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from .softbody_model import add_interpolated_volume, load_asset, load_materials, numbers


def grasp_gates(*, stable, hold_samples, clearance, slip, support,
                bilateral_fraction, penetration, released):
    """Strict fixture gates; numerical stability alone is never a grasp pass."""
    return dict(numerically_stable=bool(stable), hold_completed=hold_samples >= 2000,
                clearance=clearance >= .03, slip=slip <= .005,
                no_other_support=support <= .01,
                bilateral_hold=bilateral_fraction >= .99,
                penetration=penetration <= .001, released=bool(released))


def build_grasp_fixture(*, jacobian='sparse', integrator=None, solver='Newton',
                        mount_mode='mocap', impratio=1., weld_impedance=.9999):
    """Keep legacy mocap mode for controlled comparisons.

    Welded mounts have three translation DOFs: their velocity enters contact
    dynamics. The target weld never involves banana nodes. Rotation is fixed
    by the fixture rails, as in the legacy prescribed-orientation experiment.
    """
    if mount_mode not in ('mocap', 'welded'):
        raise ValueError('mount_mode must be mocap or welded')
    if not np.isfinite(impratio) or impratio <= 0:
        raise ValueError('impratio must be finite and positive')
    if not np.isfinite(weld_impedance) or not 0 < weld_impedance < 1:
        raise ValueError('weld_impedance must be in (0, 1)')
    if integrator is None:
        integrator = 'discrete' if hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE') else 'implicitfast'
    params = load_materials()
    banana, pad = load_asset('banana'), load_asset('pad')
    root = ET.Element('mujoco', model='offline_three_softbody_fixture')
    ET.SubElement(root, 'option', timestep=str(params['timestep_s']),
                  integrator=integrator, solver=solver, iterations='50',
                  jacobian=jacobian, cone='elliptic', impratio=str(impratio), gravity='0 0 -9.81')
    ET.SubElement(root, 'statistic', center='0 0 .03', extent='.3')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='640', offheight='480')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'light', pos='0 -.3 .5', dir='0 .3 -.5')
    ET.SubElement(world, 'geom', name='table', type='plane', size='1 1 .01',
                  friction='.8 .001 .001', solref='.002 1', solimp='.95 .99 .001',
                  rgba='.55 .5 .4 1')
    z = .001 - banana['points'][:, 2].min()
    body = ET.SubElement(world, 'body', name='banana_frame', pos=f'0 0 {z}')
    _, masses = add_interpolated_volume(root, body, 'banana', banana, params['banana'])
    mass_map = [('banana', masses, set())]
    # Pinch the middle cross-section of the scan, not its whole bounding box.
    section = banana['points'][abs(banana['points'][:, 0]) < .015]
    centre_y = (section[:, 1].min() + section[:, 1].max()) / 2
    for name, sign in (('left_pad', 1), ('right_pad', -1)):
        pos = numbers([0, centre_y + sign * .035, z + .001])
        body = ET.SubElement(world, 'body', name=name + '_mount', pos=pos)
        if mount_mode == 'mocap':
            body.set('mocap', 'true')
        else:
            ET.SubElement(world, 'body', name=name + '_target', mocap='true', pos=pos)
            for axis in np.eye(3):
                ET.SubElement(body, 'joint', type='slide', axis=numbers(axis))
            equality = root.find('equality')
            if equality is None:
                equality = ET.SubElement(root, 'equality')
            ET.SubElement(equality, 'weld', body1=name + '_target', body2=name + '_mount',
                          solref='.002 1', solimp=f'{weld_impedance} {weld_impedance} .001')
        # Bake the static rotation into the volume points. MuJoCo 3.6 native
        # interpolated material has a nonzero reference force with a rotated
        # parent frame; do not compensate that force with an external actuator.
        rotated = dict(pad)
        rotation = np.array([[0, -sign, 0], [sign, 0, 0], [0, 0, 1]])
        rotated['points'] = pad['points'] @ rotation.T
        pins = [2, 3, 6, 7] if sign == 1 else [0, 1, 4, 5]
        controls, masses = add_interpolated_volume(root, body, name, rotated,
                                                   params['pad'], control_pins=pins)
        pin_mass = masses[pins].sum()
        com = np.average(controls[pins], weights=masses[pins], axis=0)
        ET.SubElement(body, 'inertial', mass=str(pin_mass), pos=numbers(com),
                      diaginertia='1e-8 1e-8 1e-8')
        mass_map.append((name, masses, set(pins)))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    for name, masses, pins in mass_map:
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
        start = model.flex_nodeadr[fid]
        for i, bid in enumerate(model.flex_nodebodyid[start:start + 8]):
            if i in pins:
                continue
            model.body_inertia[bid] *= masses[i] / model.body_mass[bid]
            model.body_mass[bid] = masses[i]
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


def contact_report(model, data):
    """Classify flex-flex contact before looking at geom IDs (which may be -1)."""
    banana = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, 'banana')
    pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, side + '_pad'): side
            for side in ('left', 'right')}
    if banana < 0 or -1 in pads:
        raise ValueError('fixture must contain banana and both pad flexes')
    result = dict(left_normal_N=0., right_normal_N=0., other_support_normal_N=0.,
                  max_penetration_m=0., bilateral=False, contacts=0)
    groups = ('left', 'right', 'other_support')
    world_forces = {key: np.zeros(3) for key in groups}
    for key in groups:
        result[key + '_tangent_N'] = 0.
        result[key + '_contacts'] = 0
    result['contact_details'] = []
    force = np.zeros(6)
    for index in range(data.ncon):
        contact = data.contact[index]
        first, second = map(int, contact.flex)
        if banana not in (first, second):
            continue
        other = second if first == banana else first
        side = pads.get(other)
        mujoco.mj_contactForce(model, data, index, force)
        group = side or 'other_support'
        key = group + '_normal_N'
        result[key] += max(0., float(force[0]))
        # Contact frame rows are world axes; normal points from side 0 to 1.
        # mj_contactForce is the force on side 1, so reverse it for banana on 0.
        sign = -1 if first == banana else 1
        world_force = sign * (contact.frame.reshape(3, 3).T @ force[:3])
        world_forces[group] += world_force
        result[group + '_tangent_N'] += float(np.linalg.norm(force[1:3]))
        result[group + '_contacts'] += 1
        # efc_vel's tangent rows have this interpretation for elliptic cones.
        tangent_speed = None
        if (model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and
                contact.efc_address >= 0 and contact.dim >= 3):
            adr = contact.efc_address
            tangent_speed = float(np.linalg.norm(data.efc_vel[adr + 1:adr + 3]))
        result['contact_details'].append(dict(
            group=group, position_m=contact.pos.tolist(),
            normal_on_banana=(sign * contact.frame[:3]).tolist(),
            force_world_N=world_force.tolist(), tangent_speed_m_s=tangent_speed))
        result['max_penetration_m'] = max(result['max_penetration_m'], -float(contact.dist))
        result['contacts'] += 1
    result['bilateral'] = result['left_normal_N'] > .05 and result['right_normal_N'] > .05
    for group, value in world_forces.items():
        result[group + '_force_world_N'] = value.tolist()
    result['pad_upward_N'] = float(world_forces['left'][2] + world_forces['right'][2])
    return result
