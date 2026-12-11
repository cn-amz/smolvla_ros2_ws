#!/usr/bin/env python3
"""Offline meshing only. Requires trimesh, meshpy, fast-simplification, NumPy.

UV seams are welded for physics, not for texture lookup. Existing destinations
are refused. TetGen preserves the concave closed surface (never a convex hull).
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from meshpy.tet import MeshInfo, Options, build

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/smolvla_mujoco_bridge'))
from smolvla_mujoco_bridge.softbody_mesh import validate_mesh


def tetrahedralize(surface, face_count):
    welded = surface.copy()
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    if not welded.is_watertight:
        raise ValueError('source surface not watertight after UV seam weld')
    simplified = welded.simplify_quadric_decimation(face_count=face_count)
    if not simplified.is_watertight:
        raise ValueError('simplified surface not watertight')
    info = MeshInfo()
    info.set_points(simplified.vertices)
    info.set_facets(simplified.faces)
    tetra = build(info, options=Options('pYq2'))
    points, elements = np.asarray(tetra.points), np.asarray(tetra.elements)
    xyz = points[elements]
    negative = np.linalg.det(xyz[:, 1:] - xyz[:, :1]) < 0
    elements[negative] = elements[negative][:, [1, 0, 2, 3]]
    volumes = validate_mesh(points, elements)
    # Outward faces, with a count to remove internal faces.
    faces = {}
    for tet in elements:
        for local in ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)):
            face = tet[list(local)]
            key = tuple(sorted(face))
            faces.setdefault(key, []).append(face)
    boundary = np.asarray([v[0] for v in faces.values() if len(v) == 1])
    edge = xyz[:, :, None] - xyz[:, None, :]
    longest = np.linalg.norm(edge, axis=-1).max(axis=(1, 2))
    quality = 6 * volumes / longest**3
    if quality.min() < 1e-4:
        raise ValueError('extremely flat tetrahedron')
    return points, elements, boundary, quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gello-root', type=Path, default=ROOT.parent / 'gello_teleop')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    package = ROOT / 'src/smolvla_mujoco_bridge/smolvla_mujoco_bridge'
    sources = {'banana': package / 'assets/ycb_banana/textured.obj',
               'pad': args.gello_root / 'models/ag95_vendor/visual/finger_pad.stl'}
    arrays, summary = {}, {}
    for name, path in sources.items():
        source = trimesh.load(path, force='mesh', process=False)
        if name == 'pad':
            source.apply_scale(.001)
            source.apply_translation([-.0705, 0, -.12056])
        points, elements, boundary, quality = tetrahedralize(source, 360 if name == 'banana' else 100)
        # Distance against original triangle surface, without an rtree dependency.
        nearest, distance, triangle = trimesh.proximity.closest_point_naive(source, points)
        pins = np.flatnonzero(points[:, 0] >= .0044) if name == 'pad' else np.array([], dtype=int)
        if name == 'pad' and not 3 <= len(pins) < len(points):
            raise ValueError('pad must have a rear mounting face and free front')
        arrays[name] = dict(points=points, elements=elements, boundary=boundary, pins=pins)
        if name == 'banana':
            # One surface render vertex per face corner; physical nodes remain shared.
            # Lookup the original UV on the triangle nearest the coarse face centre,
            # avoiding interpolating across the original OBJ's UV seams.
            centres = points[boundary].mean(axis=1)
            _, _, tids = trimesh.proximity.closest_point_naive(source, centres)
            uv = []
            for face, tid in zip(boundary, tids):
                tri = source.triangles[tid]
                closest = trimesh.triangles.closest_point(np.repeat(tri[None], 3, axis=0), points[face])
                bary = trimesh.triangles.points_to_barycentric(np.repeat(tri[None], 3, axis=0), closest)
                uv.extend(bary @ source.visual.uv[source.faces[tid]])
            arrays[name]['surface_uv'] = np.asarray(uv)
        summary[name] = dict(source=str(path.relative_to(ROOT.parent)),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            nodes=len(points), tetrahedra=len(elements), boundary_faces=len(boundary), pins=len(pins),
            minimum_quality_6V_over_max_edge_cubed=float(quality.min()),
            bounds_m=[points.min(axis=0).tolist(), points.max(axis=0).tolist()],
            note='distance measured only on boundary nodes, not a Hausdorff bound',
            boundary_node_to_scan_max_m=float(distance[np.unique(boundary)].max()))
    args.output.mkdir(parents=True)
    for name, values in arrays.items():
        np.savez_compressed(args.output / f'{name}.npz', **values)
        summary[name]['asset_sha256'] = hashlib.sha256((args.output / f'{name}.npz').read_bytes()).hexdigest()
    summary['generator'] = dict(tetgen_options='pYq2', packages={
        n: importlib.metadata.version(n) for n in ('numpy', 'trimesh', 'meshpy', 'fast-simplification')})
    summary['license'] = 'Banana: YCB CC BY 4.0; see ../ycb_banana/ATTRIBUTION.md. Pad: derived from existing AG95 vendor visual asset; retain its upstream licensing.'
    (args.output / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
