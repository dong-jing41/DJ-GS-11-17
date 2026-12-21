import ast
import unittest
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import torch

from arguments import OptimizationParams
from utils.physics_density_control import (
    compute_density_weights, ramp_strength, validate_density_options,
)


class PhysicsDensityTest(unittest.TestCase):
    def setUp(self):
        self.parser = ArgumentParser()
        OptimizationParams(self.parser)
        self.opt = self.parser.parse_args([
            "--use_physics_density", "--do_seathru", "--use_physical_model",
        ])
        self.cam = SimpleNamespace(
            image_height=4, image_width=4, znear=0.01, zfar=100,
            world_view_transform=torch.eye(4),
            full_proj_transform=torch.tensor([
                [1., 0., 0., 0.], [0., 1., 0., 0.],
                [0., 0., 1., 1.], [0., 0., 0., 0.],
            ]),
            original_depth_image=torch.full((1, 4, 4), 2.0),
            wat3r_mask=torch.ones((1, 4, 4)),
        )
        # Valid centre, mask-rejected left, occluded centre, invisible right.
        self.xyz = torch.tensor([[0., 0., 2.], [-1., 0., 2.],
                                 [0., 0., 4.], [1., 0., 2.]])
        self.visible = torch.tensor([True, True, True, False])
        self.cam.wat3r_mask[0, 2, 1] = 0
        self.alpha = torch.full((1, 4, 4), 0.8)
        self.bg = torch.tensor([1., 0., 0.])
        self.raw = self.alpha * 2 + (1 - self.alpha) * self.bg[0]
        self.transmission = torch.full((1, 3, 4, 4), 0.2)
        self.normalized = torch.full((1, 4, 4), 0.9)

    def weights(self, mode="joint", strength=1., attenuation=True):
        self.opt.physics_density_mode = mode
        return compute_density_weights(
            self.xyz, self.visible, self.cam, self.raw, self.alpha, self.bg,
            self.transmission if attenuation else None, self.normalized, self.opt, strength,
        )

    def test_joint_and_occlusion_and_mask(self):
        w, stats = self.weights()
        torch.testing.assert_close(w.flatten(), torch.tensor([1.4, 1., 1.]))
        self.assertEqual(stats[:4].tolist(), [3., 2., 1., 1.])
        self.assertFalse(w.requires_grad)

    def test_ablation_modes(self):
        for mode, expected in [
            ("attenuation", [1.4, 1.4, 1.]),
            ("reliability", [1.5, 1., 1.]),
            ("depth", [1.5, 1.5, 1.]),
        ]:
            with self.subTest(mode=mode):
                w, _ = self.weights(mode)
                torch.testing.assert_close(w.flatten(), torch.tensor(expected))

    def test_cap_ramp_and_byte_mask(self):
        self.cam.wat3r_mask *= 255
        w, _ = self.weights(strength=0.5)
        torch.testing.assert_close(w.flatten(), torch.tensor([1.2, 1., 1.]))
        self.opt.physics_density_lambda = 3.
        w, _ = self.weights()
        torch.testing.assert_close(w.flatten(), torch.tensor([1.5, 1., 1.]))
        self.assertEqual(ramp_strength(10999, 11000, 1000), 0.)
        self.assertAlmostEqual(ramp_strength(11000, 11000, 1000), .001)
        self.assertEqual(ramp_strength(11999, 11000, 1000), 1.)

    def test_missing_invalid_and_empty(self):
        w, _ = self.weights(attenuation=False)
        self.assertTrue(torch.all(w == 1))
        self.cam.original_depth_image[0, 2, 2] = float("nan")
        w, _ = self.weights()
        self.assertTrue(torch.all(w == 1))
        self.visible[:] = False
        w, _ = self.weights()
        self.assertEqual(tuple(w.shape), (0, 1))

    def test_out_of_frame_low_alpha_and_invalid_transmission(self):
        self.xyz[0, 0] = 20.
        w, _ = self.weights()
        self.assertTrue(torch.all(w == 1))
        self.xyz[0, 0] = 0.
        self.alpha[0, 2, 2] = 0.1
        w, _ = self.weights()
        self.assertTrue(torch.all(w == 1))
        self.alpha[0, 2, 2] = 0.8
        self.transmission[0, 0, 2, 2] = float("nan")
        w, _ = self.weights()
        self.assertTrue(torch.all(w == 1))

    def test_default_disabled_and_validation(self):
        defaults = self.parser.parse_args([])
        self.assertFalse(defaults.use_physics_density)
        validate_density_options(defaults)
        validate_density_options(self.opt)
        self.opt.physics_density_start_iter = 15000
        with self.assertRaises(ValueError):
            validate_density_options(self.opt)

    def test_original_accumulator_and_weighted_gradient(self):
        # Load only the actual method, without importing CUDA rasterizer/simple_knn.
        path = Path(__file__).resolve().parents[1] / "scene" / "gaussian_model.py"
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GaussianModel")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "add_densification_stats")
        scope = {"torch": torch}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
        accumulate = scope["add_densification_stats"]
        model = SimpleNamespace(xyz_gradient_accum=torch.zeros(3, 1), denom=torch.zeros(3, 1))
        point = SimpleNamespace(grad=torch.tensor([[3.,4.,0.], [0.,2.,0.], [1.,0.,0.]]))
        before = point.grad.clone()
        visible = torch.tensor([True, False, True])
        accumulate(model, point, visible)
        torch.testing.assert_close(model.xyz_gradient_accum.flatten(), torch.tensor([5.,0.,1.]))
        accumulate(model, point, visible, torch.tensor([[1.5], [1.]]))
        torch.testing.assert_close(model.xyz_gradient_accum.flatten(), torch.tensor([12.5,0.,2.]))
        torch.testing.assert_close(model.denom.flatten(), torch.tensor([2.,0.,2.]))
        torch.testing.assert_close(point.grad, before)


if __name__ == "__main__":
    unittest.main()
