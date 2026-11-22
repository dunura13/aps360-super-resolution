import importlib.util
from pathlib import Path
import tempfile
import unittest

HAS_DEPS = all(importlib.util.find_spec(name) is not None for name in ("torch", "PIL", "skimage", "numpy"))
if HAS_DEPS:
    import numpy as np
    import torch
    from sr.data import PatchDataset, degrade
    from sr.metrics import score
    from sr.models import build_model, bicubic


@unittest.skipUnless(HAS_DEPS, "Requires installed scientific/PyTorch dependencies")
class NumericalTests(unittest.TestCase):
    def test_paired_augmentation_preserves_alignment(self):
        lr = np.arange(6*6*3, dtype=np.uint8).reshape(6, 6, 3)
        hr = lr.repeat(2, axis=0).repeat(2, axis=1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'pairs.npz'
            np.savez(path, lr=lr[None], hr=hr[None], ids=np.array(['0001']))
            dataset = PatchDataset(path, augment=True)
            for _ in range(16):
                low, high, image_id = dataset[0]
                self.assertEqual(image_id, '0001')
                self.assertTrue(torch.equal(high, low.repeat_interleave(2, 1).repeat_interleave(2, 2)))

    def test_model_shapes_gradients_and_counts(self):
        expected = {"srcnn": 20099, "residual2": 75747, "residual4": 112739}
        for name, parameters in expected.items():
            model = build_model(name)
            x = torch.rand(2, 3, 13, 17)
            y = model(x)
            self.assertEqual(tuple(y.shape), (2, 3, 26, 34))
            self.assertEqual(sum(p.numel() for p in model.parameters()), parameters)
            y.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_residual_starts_at_bicubic(self):
        x = torch.rand(1, 3, 12, 12)
        self.assertTrue(torch.equal(build_model("residual2")(x), bicubic(x)))

    def test_known_metrics(self):
        target = torch.full((3, 32, 32), 0.5)
        identical = score(target, target)
        self.assertAlmostEqual(identical["ssim"], 1, places=5)
        self.assertAlmostEqual(score(target+0.1, target)["psnr"], 20, places=4)

    def test_seeded_degradations_and_unchanged_source(self):
        x = torch.full((3, 32, 32), 0.5)
        original = x.clone()
        self.assertTrue(torch.equal(degrade(x, "noise", 360), degrade(x, "noise", 360)))
        self.assertFalse(torch.equal(degrade(x, "noise", 360), degrade(x, "noise", 361)))
        for condition in ("clean", "noise", "jpeg"):
            y = degrade(x, condition, 360)
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(y.min() >= 0 and y.max() <= 1)
        self.assertTrue(torch.equal(x, original))

    def test_overfit_small_pair(self):
        torch.manual_seed(360)
        torch.set_num_threads(2)
        model = build_model("residual2")
        x = torch.rand(1, 3, 12, 12)*0.7
        target = bicubic(x)+0.1
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        initial = torch.nn.functional.mse_loss(model(x), target).item()
        for _ in range(20):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x), target)
            loss.backward()
            optimizer.step()
        self.assertLess(torch.nn.functional.mse_loss(model(x), target).item(), initial*0.5)


if __name__ == "__main__":
    unittest.main()
