import ast
import base64
import io
import json
from pathlib import Path
import unittest
import zipfile

from sr.final_protocol import CONDITIONS, FINAL_SPLITS, encode_level, read_config
from sr.protocol import SPLITS


class FinalProtocolTests(unittest.TestCase):
    def test_full_training_partition_preserves_development_and_reserved_splits(self):
        self.assertEqual(FINAL_SPLITS["train"], [f"{index:04d}" for index in range(1, 801)])
        self.assertEqual(FINAL_SPLITS["validation"], SPLITS["validation"])
        self.assertEqual(FINAL_SPLITS["test"], SPLITS["test"])
        self.assertEqual(len(set().union(*map(set, FINAL_SPLITS.values()))), 850)

    def test_degradation_codes_are_signed_and_ordered_by_severity(self):
        cfg = read_config("configs/final.json")
        clean, noise, jpeg = [encode_level(c, cfg["noise_sigma"], cfg["jpeg_quality"]) for c in CONDITIONS]
        self.assertEqual(clean, 0)
        self.assertAlmostEqual(noise, 50 / 255)
        self.assertAlmostEqual(jpeg, -0.4)
        self.assertGreater(encode_level("noise", 10 / 255, 60), noise)
        self.assertLess(encode_level("jpeg", 5 / 255, 40), jpeg)

    def test_final_notebook_embeds_current_sources(self):
        path = Path("notebooks/APS360_Final_Colab.ipynb")
        notebook = json.loads(path.read_text())
        trees = [ast.parse("".join(cell["source"])) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        (payload,) = [ast.literal_eval(node.value) for tree in trees for node in tree.body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "SOURCE_ZIP" for target in node.targets)]
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn("sr/final_experiment.py", archive.namelist())
            self.assertIn("configs/final.json", archive.namelist())
            for name in archive.namelist():
                self.assertEqual(archive.read(name), Path(name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
