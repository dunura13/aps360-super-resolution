import unittest
from sr.protocol import SPLITS, aligned_box, load_config, pair_paths


class ProtocolTests(unittest.TestCase):
    def test_splits_are_exact_and_disjoint(self):
        self.assertEqual([len(SPLITS[s]) for s in ("train", "validation", "test")], [200, 25, 25])
        self.assertEqual(len(set().union(*map(set, SPLITS.values()))), 250)
        self.assertEqual(SPLITS["test"], [f"{i:04d}" for i in range(826, 851)])

    def test_crop_alignment(self):
        self.assertEqual(aligned_box(7, 11, 48), (14, 22, 110, 118))

    def test_test_uses_public_validation_source(self):
        lr, hr = pair_paths("data", "test", "0826")
        self.assertEqual(lr.as_posix(), "data/DIV2K_valid_LR_bicubic/X2/0826x2.png")
        self.assertEqual(hr.as_posix(), "data/DIV2K_valid_HR/0826.png")

    def test_config(self):
        cfg = load_config()
        self.assertEqual(cfg["scale"], 2)
        self.assertEqual(len(SPLITS["train"])*cfg["patches_per_image"], 3200)


if __name__ == "__main__":
    unittest.main()
