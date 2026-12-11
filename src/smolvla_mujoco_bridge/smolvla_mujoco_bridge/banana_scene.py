"""Compile a temporary YCB variant without editing the shared planning XML."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco


@contextmanager
def banana_scene_path(source, variant):
    source = Path(source).absolute()
    if variant == 'capsule':
        yield str(source)
        return
    if variant != 'ycb':
        raise ValueError("banana_model must be 'capsule' or 'ycb'")
    assets = Path(__file__).parent / 'assets/ycb_banana'
    metadata = json.loads((assets / 'manifest.json').read_text())
    # MuJoCo expands all includes and their per-file asset directories.
    spec = mujoco.MjSpec.from_file(str(source))
    spec.compiler.meshdir = str(source.parent / spec.compiler.meshdir)
    spec.compiler.texturedir = str(source.parent / spec.compiler.texturedir)
    root = ET.fromstring(spec.to_xml())
    body = root.find(".//body[@name='banana']")
    asset = root.find('asset')
    if body is None or asset is None:
        raise ValueError('scene must contain banana body and assets')
    for geom in list(body.findall('geom')):
        if geom.get('name') != 'banana_collision':
            body.remove(geom)
    inertia = body.find('inertial')
    if inertia is None:
        raise ValueError('banana inertial element is missing')
    inertia.attrib.clear()
    matrix = metadata['inertia_kg_m2']
    inertia.set('mass', str(metadata['mass_kg']))
    inertia.set('pos', ' '.join(map(str, metadata['com_m'])))
    inertia.set('fullinertia', ' '.join(map(str, [matrix[0][0], matrix[1][1], matrix[2][2],
                                                matrix[0][1], matrix[0][2], matrix[1][2]])))
    ET.SubElement(asset, 'texture', name='banana_ycb_texture', type='2d',
                  file=str(assets / 'texture_map.png'))
    ET.SubElement(asset, 'material', name='banana_ycb_material', texture='banana_ycb_texture',
                  rgba='1 1 1 1', specular='.1', shininess='.1')
    ET.SubElement(asset, 'mesh', name='banana_ycb_visual_mesh', file=str(assets / 'textured.obj'))
    ET.SubElement(body, 'geom', name='banana_ycb_visual', type='mesh', mesh='banana_ycb_visual_mesh',
                  material='banana_ycb_material', contype='0', conaffinity='0', group='2', mass='0')
    for i, filename in enumerate(metadata['collision_parts']):
        name = f'banana_ycb_collision_{i:02d}'
        ET.SubElement(asset, 'mesh', name=name, file=str(assets / filename))
        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name, group='3',
                      rgba='0 0 0 0', contype='1', conaffinity='1',
                      friction='1.2 .01 .001', mass='0')
    with tempfile.TemporaryDirectory(prefix='smolvla-ycb-scene-') as tmp:
        destination = Path(tmp) / 'scene.xml'
        ET.ElementTree(root).write(destination, encoding='unicode')
        yield str(destination)
