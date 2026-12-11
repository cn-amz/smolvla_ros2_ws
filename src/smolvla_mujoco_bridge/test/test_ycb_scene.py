import unittest
import numpy as np
import mujoco

from smolvla_mujoco_bridge.scene import FruitScene


class YcbSceneTest(unittest.TestCase):
    def test_ycb_has_textured_visual_and_multiple_collision_parts(self):
        scene = FruitScene(banana_model='ycb')
        try:
            scene.reset()
            model = scene._environment.model
            visual = model.geom('banana_ycb_visual').id
            self.assertEqual(model.geom_contype[visual], 0)
            self.assertEqual(model.geom_conaffinity[visual], 0)
            self.assertGreaterEqual(model.geom_matid[visual], 0)
            parts = [i for i in range(model.ngeom)
                     if model.geom(i).name.startswith('banana_ycb_collision_')]
            self.assertGreater(len(parts), 1)
            for i in parts:
                self.assertEqual(model.geom_type[i], mujoco.mjtGeom.mjGEOM_MESH)
                self.assertNotEqual(model.geom_contype[i], 0)
            action = scene.state()
            for _ in range(100):
                scene.step(action)
            self.assertTrue(np.all(np.isfinite(scene._environment.data.qpos)))
            self.assertFalse(scene._environment._ag95_banana_attached)
        finally:
            scene.close()

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            FruitScene(banana_model='typo')


if __name__ == '__main__':
    unittest.main()
