"""Reduced-order materials must preserve geometry/mass and deform stably."""
import unittest
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import mujoco
import numpy as np

from smolvla_mujoco_bridge.softbody_model import build_material_model, load_asset
from smolvla_mujoco_bridge.softbody_mesh import lumped_masses
from smolvla_mujoco_bridge.softbody_diagnostics import checked_step


class InterpolatedTests(unittest.TestCase):
    def test_free_banana_mass_geometry_and_deformation_dofs(self):
        model = build_material_model('banana', representation='trilinear')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertEqual(model.nv, 24)
        self.assertEqual(model.nflexvert, 213)
        self.assertEqual(model.ngeom, 1)
        self.assertEqual(model.neq, 0)
        self.assertAlmostEqual(model.body_mass.sum(), .12)
        asset = load_asset('banana')
        offset = [0, 0, .001 - asset['points'][:, 2].min()]
        np.testing.assert_allclose(data.flexvert_xpos, asset['points'] + offset, atol=1e-10)
        # Reduced mass must not shift COM to the centre of the bounding box.
        weights = lumped_masses(asset['points'], asset['elements'], .12)
        com = np.average(asset['points'], weights=weights, axis=0) + offset
        actual = np.average(data.xpos[model.body_mass > 0],
                            weights=model.body_mass[model.body_mass > 0], axis=0)
        np.testing.assert_allclose(actual, com, atol=1e-10)

    def test_pad_rear_control_face_is_attached_but_front_is_free(self):
        model = build_material_model('pad', representation='trilinear')
        self.assertEqual(model.nv, 12)
        self.assertAlmostEqual(model.body_mass.sum(), .008)
        mount = model.body('material_mount').id
        np.testing.assert_array_equal(model.flex_nodebodyid[4:], [mount] * 4)
        self.assertTrue(np.all(model.flex_nodebodyid[:4] != mount))

    def test_ten_seconds_gravity_has_no_reset_or_inversion(self):
        model = build_material_model('banana', representation='trilinear', gravity=True)
        data = mujoco.MjData(model)
        elements = load_asset('banana')['elements']
        for _ in range(10000):
            checked_step(model, data, elements)
        self.assertAlmostEqual(data.time, 10., places=7)
        self.assertLess(np.abs(data.qvel).max(), .01)
        self.assertGreater(data.flexvert_xpos[:, 2].min(), -.001)

    def test_pad_loading_deforms_and_recovers_without_projection(self):
        model = build_material_model('pad', representation='trilinear')
        data = mujoco.MjData(model)
        elements = load_asset('pad')['elements']
        for _ in range(300):
            data.qfrc_applied[::3] = .05
            checked_step(model, data, elements)
        peak = np.linalg.norm(data.qpos)
        self.assertGreater(peak, 1e-6)
        data.qfrc_applied[:] = 0
        for _ in range(2000):
            checked_step(model, data, elements)
        self.assertLess(np.linalg.norm(data.qpos), peak * .1)

    def test_unknown_representation_rejected(self):
        with self.assertRaises(ValueError):
            build_material_model('banana', representation='rigid_fallback')

    def test_compression_fixture_preserves_unloaded_geometry(self):
        for name in ('banana', 'pad'):
            model = build_material_model(name, representation='trilinear', compression_fixture=True)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            asset = load_asset(name)
            offset = [0, 0, .001 - asset['points'][:, 2].min() if name == 'banana' else .05]
            np.testing.assert_allclose(data.flexvert_xpos, asset['points'] + offset, atol=1e-10)
            self.assertEqual(model.nmocap, 2 if name == 'banana' else 1)
            checked_step(model, data, asset['elements'])

    def test_frictionless_plate_compression_does_not_explode(self):
        # Detects redundant friction-pyramid constraints on a frictionless plate.
        model = build_material_model('pad', representation='trilinear', compression_fixture=True)
        data = mujoco.MjData(model)
        elements = load_asset('pad')['elements']
        origin = data.mocap_pos.copy()
        for i in range(100):
            data.mocap_pos[0, 0] = origin[0, 0] + i * 1e-6
            checked_step(model, data, elements)
        self.assertGreater(data.qpos.max(), 1e-6)

    def test_offline_cli_actually_selects_interpolated_material(self):
        script = Path(__file__).resolve().parents[3] / 'scripts/probe_softbody_materials.py'
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'report.json'
            result = subprocess.run([sys.executable, str(script), '--output', str(output),
                                     '--representation', 'trilinear', '--seconds', '.02'],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads(output.read_text())
            self.assertEqual([r['independent_dofs'] for r in report['results']], [24, 12])
            self.assertTrue(all(r['status'] == 'passed' for r in report['results']))


if __name__ == '__main__':
    unittest.main()
