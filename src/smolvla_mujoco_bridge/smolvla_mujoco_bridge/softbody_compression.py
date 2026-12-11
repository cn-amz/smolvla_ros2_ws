"""Conservative compression energy added to soft pads below half rest volume.

W = K V0 [(J-J0)-J0 log(J/J0)] for J<J0, else zero. This is an
experimental large-compression constitutive extension, not a discrete guarantee
against inversion. Ordinary elastic response and every-step health checks stay.
"""
import mujoco
import numpy as np
from .softbody_mesh import signed_volumes


def compression_energy_forces(points, elements, reference_volumes, bulk_modulus, threshold=.5):
    p = points[elements]
    a, b, c = (p[:, i]-p[:, 0] for i in (1, 2, 3))
    bc = np.cross(b, c)
    ratios = np.einsum('ij,ij->i', a, bc)/(6*reference_volumes)
    if not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise RuntimeError('compression response encountered nonpositive or nonfinite volume')
    active = ratios < threshold
    forces = np.zeros_like(points)
    if not np.any(active):
        return 0., forces, ratios
    j = ratios[active]
    pressure = bulk_modulus*(threshold/j-1)
    g = np.stack((bc[active], np.cross(c[active], a[active]), np.cross(a[active], b[active])), axis=1)/6
    g = np.concatenate((-g.sum(axis=1)[:, None], g), axis=1)
    np.add.at(forces, elements[active].ravel(), (pressure[:, None, None]*g).reshape(-1, 3))
    energy = bulk_modulus*np.sum(reference_volumes[active]*(j-threshold-threshold*np.log(j/threshold)))
    return float(energy), forces, ratios


class PadCompression:
    def __init__(self, model, flex_ids, asset, material):
        self.flex_ids, self.asset = flex_ids, asset
        self.bulk = material['young']/(3*(1-2*material['poisson']))
        points = asset['points']
        t = (points-points.min(0))/np.ptp(points, axis=0)
        corners = np.array(list(np.ndindex(2, 2, 2)))
        self.weights = np.prod(np.where(corners[None], t[:, None], 1-t[:, None]), axis=2)
        self.reference = signed_volumes(points, asset['elements'])
        self.generalized = np.zeros(model.nv)

    def force(self, model, data):
        self.generalized[:] = 0
        for fid in self.flex_ids:
            start = model.flex_vertadr[fid]
            points = data.flexvert_xpos[start:start+len(self.asset['points'])]
            _, forces, _ = compression_energy_forces(points, self.asset['elements'], self.reference, self.bulk)
            controls = self.weights.T @ forces
            start = model.flex_nodeadr[fid]
            for i, force in enumerate(controls):
                if not np.any(force):
                    continue
                node = start+i
                body = int(model.flex_nodebodyid[node])
                position = data.xpos[body]+data.xmat[body].reshape(3, 3) @ model.flex_node[node]
                # Rear pins share a body, but each has its own moment arm.
                mujoco.mj_applyFT(model, data, force, np.zeros(3), position, body, self.generalized)
        return self.generalized


_CORNERS = np.array(list(np.ndindex(2, 2, 2)))


class TrilinearVolume:
    """Volume ratio of the 8-node trilinear map itself, J = det(dx/dX).

    The collision tetrahedra follow this map, but straight-sided sliver
    tetrahedra (quality ~1e-3) turn a mild bend of the map into an apparent
    near-total collapse. The map is the actual deformation degree of freedom,
    so J is sampled where material exists: every tetrahedron centroid, then
    every mesh vertex. Centroid samples come first, one per element.
    """

    def __init__(self, flex_ids, asset):
        self.flex_ids, self.asset = list(flex_ids), asset
        points, elements = asset['points'], asset['elements']
        low, high = points.min(0), points.max(0)
        self.extent = high-low
        t = (points-low)/self.extent
        samples = np.concatenate((t[elements].mean(axis=1), t))
        self.n_elements = len(elements)
        self.reference_volumes = signed_volumes(points, elements)
        self.gradients = self._weight_gradients(samples)
        self.centroid_gradients = self.gradients[:self.n_elements]
        # One BLAS product per call: (3x8) nodes^T times (8 x 3S) stacked gradients.
        self._stacked = np.ascontiguousarray(self.gradients.transpose(1, 0, 2).reshape(8, -1))
        self._centroid_stacked = np.ascontiguousarray(self.centroid_gradients.transpose(1, 0, 2).reshape(8, -1))
        self.rest_det = self._det(self._jacobians(low+_CORNERS*self.extent, self._stacked))
        # Collision-surface fold check: each boundary triangle's deformed normal
        # must agree in sign with the continuum normal cof(F) n0 at its centroid.
        self.boundary = np.asarray(asset['boundary']).reshape(-1, 3)
        self.n_points = len(points)
        b = points[self.boundary]
        self.rest_normals = np.cross(b[:, 1]-b[:, 0], b[:, 2]-b[:, 0])
        face = self._weight_gradients((b.mean(axis=1)-low)/self.extent)
        self._face_stacked = np.ascontiguousarray(face.transpose(1, 0, 2).reshape(8, -1))

    def _weight_gradients(self, t):
        # d w_n / d X for each sample and node, shape (S, 8, 3).
        g = np.empty((len(t), 8, 3))
        for a in range(3):
            w = np.ones((len(t), 8))
            for b in range(3):
                if a == b:
                    w = w*np.where(_CORNERS[None, :, b], 1., -1.)/self.extent[b]
                else:
                    w = w*np.where(_CORNERS[None, :, b], t[:, None, b], 1-t[:, None, b])
            g[:, :, a] = w
        return g

    @staticmethod
    def _jacobians(nodes, stacked):
        # F[s, i, j] = sum_n nodes[n, i] dw_n/dX_j at sample s.
        return (nodes.T @ stacked).reshape(3, -1, 3).transpose(1, 0, 2)

    @staticmethod
    def _det(f):
        # Closed-form 3x3 determinant, identical to the column triple product.
        return (f[:, 0, 0]*(f[:, 1, 1]*f[:, 2, 2]-f[:, 1, 2]*f[:, 2, 1])
                - f[:, 0, 1]*(f[:, 1, 0]*f[:, 2, 2]-f[:, 1, 2]*f[:, 2, 0])
                + f[:, 0, 2]*(f[:, 1, 0]*f[:, 2, 1]-f[:, 1, 1]*f[:, 2, 0]))

    @staticmethod
    def nodes(model, data, fid):
        start = model.flex_nodeadr[fid]
        bodies = model.flex_nodebodyid[start:start+8]
        return data.xpos[bodies]+np.einsum('nij,nj->ni', data.xmat[bodies].reshape(-1, 3, 3),
                                           model.flex_node[start:start+8])

    def surface_alignment(self, nodes, vertices):
        """Per boundary face: deformed normal . cof(F) n0 (must stay > 0)."""
        f = self._jacobians(nodes, self._face_stacked)
        c1, c2, c3 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        n0 = self.rest_normals
        continuum = (n0[:, :1]*np.cross(c2, c3)+n0[:, 1:2]*np.cross(c3, c1)+n0[:, 2:]*np.cross(c1, c2))
        v = vertices[self.boundary]
        return np.einsum('ij,ij->i', np.cross(v[:, 1]-v[:, 0], v[:, 2]-v[:, 0]), continuum)

    def folded_surface(self, model, data):
        for fid in self.flex_ids:
            adr = model.flex_vertadr[fid]
            if np.min(self.surface_alignment(self.nodes(model, data, fid),
                                             data.flexvert_xpos[adr:adr+self.n_points])) <= 0:
                return True
        return False

    def ratios(self, model, data):
        return np.concatenate([self._det(self._jacobians(self.nodes(model, data, fid), self._stacked))/self.rest_det
                               for fid in self.flex_ids])


class TrilinearCompression(TrilinearVolume):
    """Same conservative energy as compression_energy_forces, on the map's J.

    W = K sum_e V0_e [(J_e-J0)-J0 log(J_e/J0)] for J_e<J0, J_e = det F at the
    element centroid. dJ/dx_n = cof(F) grad w_n, applied directly to nodes.
    """

    def __init__(self, model, flex_ids, asset, material, threshold=.5):
        super().__init__(flex_ids, asset)
        self.bulk = material['young']/(3*(1-2*material['poisson']))
        self.threshold = threshold
        self.generalized = np.zeros(model.nv)

    def energy_forces(self, nodes):
        f = self._jacobians(nodes, self._centroid_stacked)
        j = self._det(f)/self.rest_det[:self.n_elements]
        if not np.isfinite(j).all() or np.any(j <= 0):
            raise RuntimeError('compression response encountered nonpositive or nonfinite volume')
        forces = np.zeros((8, 3))
        active = j < self.threshold
        if not np.any(active):
            return 0., forces, j
        cof = np.linalg.det(f[active])[:, None, None]*np.linalg.inv(f[active]).transpose(0, 2, 1)
        pressure = self.bulk*(self.threshold/j[active]-1)*self.reference_volumes[active]
        grad_j = np.einsum('sij,snj->sni', cof, self.centroid_gradients[active])/self.rest_det[:self.n_elements][active, None, None]
        forces = np.einsum('s,sni->ni', pressure, grad_j)
        ja = j[active]
        energy = self.bulk*np.sum(self.reference_volumes[active]*(ja-self.threshold-self.threshold*np.log(ja/self.threshold)))
        return float(energy), forces, j

    def force(self, model, data):
        self.generalized[:] = 0
        for fid in self.flex_ids:
            nodes = self.nodes(model, data, fid)
            _, controls, _ = self.energy_forces(nodes)
            start = model.flex_nodeadr[fid]
            for i, force in enumerate(controls):
                if not np.any(force):
                    continue
                body = int(model.flex_nodebodyid[start+i])
                mujoco.mj_applyFT(model, data, force, np.zeros(3), nodes[i], body, self.generalized)
        return self.generalized
