"""Runtime-only NumPy checks and interpolation for volumetric soft assets."""
import numpy as np


def signed_volumes(points, elements):
    p = np.asarray(points, dtype=float)[np.asarray(elements, dtype=int)]
    return np.linalg.det(p[:, 1:] - p[:, :1]) / 6.


def validate_mesh(points, elements):
    points, elements = np.asarray(points), np.asarray(elements)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 4
            or not np.isfinite(points).all()):
        raise ValueError('points must be finite Nx3, N>=4')
    if (elements.ndim != 2 or elements.shape[1] != 4 or not len(elements)
            or not np.issubdtype(elements.dtype, np.integer)
            or elements.min() < 0 or elements.max() >= len(points)):
        raise ValueError('elements must be valid integer Mx4 indices')
    volumes = signed_volumes(points, elements)
    if not np.isfinite(volumes).all() or np.any(volumes <= 1e-15):
        raise ValueError('nonpositive or degenerate tetrahedron')
    if len(np.unique(elements)) != len(points):
        raise ValueError('unused mesh vertices')
    # Connectivity through faces, not a single touching vertex/edge.
    neighbors, faces = [set() for _ in elements], {}
    for i, tet in enumerate(elements):
        for omitted in range(4):
            face = tuple(sorted(np.delete(tet, omitted)))
            faces.setdefault(face, []).append(i)
    for attached in faces.values():
        if len(attached) > 2:
            raise ValueError('nonmanifold volume boundary')
        if len(attached) == 2:
            a, b = attached
            neighbors[a].add(b)
            neighbors[b].add(a)
    visited, pending = set(), [0]
    while pending:
        index = pending.pop()
        if index not in visited:
            visited.add(index)
            pending.extend(neighbors[index] - visited)
    if len(visited) != len(elements):
        raise ValueError('disconnected tetrahedral components')
    return volumes


def lumped_masses(points, elements, total_mass):
    if not np.isfinite(total_mass) or total_mass <= 0:
        raise ValueError('mass must be finite and positive')
    volumes = validate_mesh(points, elements)
    masses = np.zeros(len(points))
    np.add.at(masses, np.asarray(elements).ravel(),
              np.repeat(volumes / volumes.sum() * total_mass / 4., 4))
    return masses


def validate_material(params):
    for key in ('young', 'poisson', 'damping', 'mass', 'friction'):
        if key not in params or not np.isfinite(params[key]):
            raise ValueError(f'{key} must be finite')
    if (params['young'] <= 0 or not -1 < params['poisson'] < .5
            or params['damping'] < 0 or params['mass'] <= 0 or params['friction'] < 0):
        raise ValueError('invalid elastic material parameters')
    return dict(params)


def bind_surface(points, elements, surface):
    """Return tetra indices/weights; reject points outside the volume."""
    validate_mesh(points, elements)
    points, elements = np.asarray(points), np.asarray(elements)
    surface = np.asarray(surface)
    if surface.ndim != 2 or surface.shape[1] != 3 or not np.isfinite(surface).all():
        raise ValueError('surface must be finite Nx3')
    tets = points[elements]
    inverse = np.linalg.inv((tets[:, 1:] - tets[:, :1]).transpose(0, 2, 1))
    indices, weights = [], []
    for point in surface:
        xyz = np.einsum('nij,nj->ni', inverse, point - tets[:, 0])
        bary = np.column_stack((1 - xyz.sum(axis=1), xyz))
        selected = int(np.argmax(bary.min(axis=1)))
        if bary[selected].min() < -1e-7:
            raise ValueError('surface vertex outside volume')
        indices.append(elements[selected])
        weights.append(bary[selected])
    return np.asarray(indices, dtype=int), np.asarray(weights)
