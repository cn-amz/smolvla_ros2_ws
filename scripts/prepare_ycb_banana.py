"""Offline asset conversion; requires trimesh, coacd, scipy (not runtime deps).

Input: official 011_banana_google_16k.tgz. Output: textured mesh, convex parts,
and reproducibility metadata. Refuses to overwrite an existing output folder.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile

import coacd
import numpy as np
import trimesh

SOURCE = 'https://ycb-benchmarks.s3.amazonaws.com/data/google/011_banana_google_16k.tgz'
SHA256 = 'bad03e98066dec02ea1536ff2fa58f068efa97e9dbc89fceb4418f1ec633c881'


def prepare(archive, output):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError('YCB archive SHA256 mismatch')
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix='ycb-banana-') as tmp:
        root = Path(tmp)
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter='data')
        source = root / '011_banana/google_16k'
        lines = (source / 'textured.obj').read_text().splitlines()
        vertices = np.array([[float(v) for v in line.split()[1:]]
                             for line in lines if line.startswith('v ')])
        _, vectors = np.linalg.eigh(np.cov(vertices[:, :2].T))
        axis = vectors[:, -1]
        if axis[1] < 0:
            axis = -axis
        rotation = np.array([[*axis, 0], [-axis[1], axis[0], 0], [0, 0, 1]])
        rotated = vertices @ rotation.T
        offset = -(rotated.min(0) + rotated.max(0)) / 2
        offset[2] = -.009 - rotated[:, 2].min()
        output.mkdir(parents=True)
        transformed = []
        for line in lines:
            if line.startswith(('v ', 'vn ')):
                tag, *values = line.split()
                value = rotation @ np.array(values, dtype=float)
                if tag == 'v':
                    value += offset
                line = tag + ' ' + ' '.join(f'{x:.9g}' for x in value)
            transformed.append(line)
        (output / 'textured.obj').write_text('\n'.join(transformed) + '\n')
        for name in ('textured.mtl', 'texture_map.png'):
            (output / name).write_bytes((source / name).read_bytes())
        mesh = trimesh.load(source / 'nontextured.stl', force='mesh')
        mesh.vertices = mesh.vertices @ rotation.T + offset
        parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces),
                               threshold=.04, max_convex_hull=16,
                               resolution=2000, mcts_iterations=50, seed=0)
        names = []
        for i, (v, f) in enumerate(parts):
            name = f'collision_{i:02d}.obj'
            trimesh.Trimesh(v, f, process=False).export(output / name)
            names.append(name)
        mass = .12  # Keep baseline mass for A/B; not measured YCB fruit mass.
        inertia = mesh.moment_inertia * (mass / mesh.mass)
        manifest = dict(source=SOURCE, archive_sha256=SHA256,
                        license='CC-BY-4.0', units='metres', mass_kg=mass,
                        mass_note='baseline simulation assumption, not measured',
                        bounds_m=mesh.bounds.tolist(), rotation=rotation.tolist(),
                        translation_m=offset.tolist(), com_m=mesh.center_mass.tolist(),
                        inertia_kg_m2=inertia.tolist(), collision_parts=names,
                        coacd=dict(threshold=.04, max_convex_hull=16, seed=0,
                                   resolution=2000, mcts_iterations=50))
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
