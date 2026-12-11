#!/usr/bin/env python3
"""Re-tetrahedralise the pad interior on its EXISTING boundary surface.

Boundary triangles, boundary node coordinates and the rear mounting face are
kept bit-for-bit; only interior connectivity (plus optional Steiner points
strictly inside) changes. Purpose: remove sliver tetrahedra whose discrete
volume ratio collapses under a mild trilinear map (2026-09-27 root cause).
Run with an isolated env providing meshpy; writes a NEW asset, never overwrites.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
from meshpy.tet import MeshInfo, Options, build

def volumes(p, e):
    x = p[e]; return np.linalg.det(x[:, 1:]-x[:, :1])/6

def quality(p, e):
    v = volumes(p, e); x = p[e]
    L = np.max([np.linalg.norm(x[:, i]-x[:, j], axis=1) for i in range(4) for j in range(i+1, 4)], axis=0)
    return 6*v/L**3

def main():
    a = argparse.ArgumentParser(); a.add_argument('--source', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True); a.add_argument('--switches', default='pYq1.4a2e-8')
    args = a.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    src = dict(np.load(args.source)); P, E, B = src['points'], src['elements'], src['boundary']
    used = np.unique(B); remap = -np.ones(len(P), int); remap[used] = np.arange(len(used))
    info = MeshInfo(); info.set_points(P[used]); info.set_facets(remap[B].tolist())
    tet = build(info, options=Options(args.switches))
    Q = np.asarray(tet.points); F = np.asarray(tet.elements)
    neg = volumes(Q, F) < 0; F[neg] = F[neg][:, [1, 0, 2, 3]]
    # 'Y' keeps boundary: first len(used) points must be the original surface nodes.
    if not np.array_equal(Q[:len(used)], P[used]): raise RuntimeError('boundary nodes moved')
    def on_surface(x, tol=1e-9):
        # Point lies inside (within tol) some ORIGINAL boundary triangle.
        tri = P[B]; n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]); area2 = np.linalg.norm(n, axis=1)
        n = n/area2[:, None]; d = np.einsum('ij,ij->i', x-tri[:, 0], n)
        proj = x-d[:, None]*n
        bary = np.stack([np.einsum('ij,ij->i', np.cross(tri[:, (k+2) % 3]-tri[:, (k+1) % 3], proj-tri[:, (k+1) % 3]), n)
                         for k in range(3)], 1)/area2[:, None]
        return bool(np.any((np.abs(d) < tol) & (bary.min(1) > -1e-7)))
    faces = {}
    for t in F:
        for loc in ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)):
            f = t[list(loc)]; faces.setdefault(tuple(sorted(f)), []).append(f)
    boundary = np.asarray([v[0] for v in faces.values() if len(v) == 1])
    same_faces = {tuple(sorted(f)) for f in boundary} == {tuple(sorted(f)) for f in remap[B]}
    # Boundary may be refined, never reshaped: every boundary node on an original triangle,
    # identical enclosed volume and surface area.
    surface_nodes = np.unique(boundary)
    if not all(on_surface(Q[i]) for i in surface_nodes): raise RuntimeError('boundary node off original surface')
    def area(p, f): return float(np.linalg.norm(np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]]), axis=1).sum()/2)
    if not np.isclose(area(Q, boundary), area(P, B), rtol=1e-12, atol=0): raise RuntimeError('surface area changed')
    if not np.isclose(volumes(Q, F).sum(), volumes(P, E).sum(), rtol=1e-12, atol=0): raise RuntimeError('volume changed')
    pins = np.flatnonzero(Q[:, 0] >= .0044)
    old_pins = set(map(tuple, np.round(P[src['pins']], 12))); new_pins = set(map(tuple, np.round(Q[pins], 12)))
    if not old_pins <= new_pins: raise RuntimeError('original mounting face nodes lost')
    q_old, q_new = quality(P, E), quality(Q, F)
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output/'pad.npz', points=Q, elements=F, boundary=boundary, pins=pins)
    rep = dict(source=str(args.source), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
               switches=args.switches, nodes=[len(P), len(Q)], tetrahedra=[len(E), len(F)],
               boundary_faces=[len(B), len(boundary)], pins=[len(src['pins']), len(pins)],
               steiner_points=int(len(Q)-len(used)), boundary_unchanged_triangulation=same_faces,
               surface_steiner_points=int(len(set(np.unique(boundary))-set(range(len(used))))),
               volume_m3=[float(volumes(P, E).sum()), float(volumes(Q, F).sum())],
               quality_min=[float(q_old.min()), float(q_new.min())],
               quality_p1=[float(np.percentile(q_old, 1)), float(np.percentile(q_new, 1))],
               quality_below_0p005=[int((q_old < .005).sum()), int((q_new < .005).sum())],
               bounds=[Q.min(0).tolist(), Q.max(0).tolist()],
               asset_sha256=hashlib.sha256((args.output/'pad.npz').read_bytes()).hexdigest())
    (args.output/'remesh.json').write_text(json.dumps(rep, indent=1)+'\n'); print(json.dumps(rep, indent=1))

if __name__ == '__main__': main()
