"""Catch incorrect tetra orientation, disconnected assets and nodal mass loss."""
import unittest
import numpy as np

from smolvla_mujoco_bridge import softbody_mesh as mesh


class MeshTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[0., 0., 0.], [1., 0., 0.],
                                [0., 1., 0.], [0., 0., 1.]])
        self.elements = np.array([[0, 1, 2, 3]])

    def test_volume_and_mass(self):
        np.testing.assert_allclose(mesh.validate_mesh(self.points, self.elements), [1/6])
        np.testing.assert_allclose(mesh.lumped_masses(self.points, self.elements, .12),
                                   [.03, .03, .03, .03])

    def test_inverted_or_flat_rejected(self):
        for element in ([[0, 2, 1, 3]], [[0, 1, 2, 2]]):
            with self.assertRaises(ValueError):
                mesh.validate_mesh(self.points, np.array(element))

    def test_disconnected_rejected(self):
        points = np.vstack((self.points, self.points + 3))
        with self.assertRaises(ValueError):
            mesh.validate_mesh(points, np.array([[0, 1, 2, 3], [4, 5, 6, 7]]))

    def test_unused_node_rejected(self):
        with self.assertRaises(ValueError):
            mesh.validate_mesh(np.vstack((self.points, [5, 5, 5])), self.elements)

    def test_invalid_material_rejected(self):
        for key, value in [('young', 0), ('poisson', .5), ('poisson', -1),
                           ('damping', -1), ('mass', 0), ('friction', float('nan'))]:
            params = dict(young=50000., poisson=.35, damping=.001, mass=.12, friction=.8)
            params[key] = value
            with self.assertRaises(ValueError):
                mesh.validate_material(params)

    def test_barycentric_binding_reproduces_affine_motion(self):
        query = np.array([[.1, .2, .3], [0., 0., 0.]])
        indices, weights = mesh.bind_surface(self.points, self.elements, query)
        np.testing.assert_allclose(weights.sum(axis=1), [1., 1.])
        transform = np.diag([2., 3., 4.])
        moved = self.points @ transform + [4., 5., 6.]
        result = np.einsum('ni,nij->nj', weights, moved[indices])
        np.testing.assert_allclose(result, [[4.2, 5.6, 7.2], [4., 5., 6.]])

    def test_outside_binding_rejected(self):
        with self.assertRaises(ValueError):
            mesh.bind_surface(self.points, self.elements, np.array([[8., 8., 8.]]))


if __name__ == '__main__':
    unittest.main()
