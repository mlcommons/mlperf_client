"""Small offline regression tests; full checkpoint reproduction is separate."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile, ZIP_STORED

import numpy as np
import openvino as ov
from openvino import opset13 as ops

import graph_builder
import recipe


class RecipeTests(unittest.TestCase):
    def test_source_integrity_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weights.bin").write_bytes(b"quantized")
            (root / "config.json").write_bytes(b'{"test":1}')
            manifest = {"files": [
                {"path": "weights.bin", "size": 9,
                 "sha256": hashlib.sha256(b"quantized").hexdigest()},
                {"path": "config.json", "size": 10, "git_blob_sha1": hashlib.sha1(
                    b'blob 10\0{"test":1}', usedforsecurity=False
                ).hexdigest()},
            ]}
            recipe.verify_source(root, manifest)
            (root / "weights.bin").write_bytes(b"QUANTIZED")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                recipe.verify_source(root, manifest)
            (root / "weights.bin").write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                recipe.verify_source(root, manifest)

    def test_deterministic_zip_and_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.bin").write_bytes(b"\x01\x02")
            (root / "two.xml").write_bytes(b"<net/>")
            for name in ("first.zip", "second.zip"):
                recipe.archive(root / name, root, ("two.xml", "one.bin"), ZIP_STORED)
            self.assertEqual((root / "first.zip").read_bytes(), (root / "second.zip").read_bytes())
            with ZipFile(root / "first.zip") as bundle:
                self.assertEqual(bundle.namelist(), ["two.xml", "one.bin"])
                self.assertIsNone(bundle.testzip())

    def test_vision_positions(self):
        config = {
            "spatial_merge_size": 2, "num_position_embeddings": 2304,
            "hidden_size": 1152, "num_heads": 16,
        }
        indices, weights, permutation, rotary = graph_builder.vision_positions(48, 86, config)
        self.assertEqual(indices.shape, (4, 4128))
        np.testing.assert_allclose(weights.sum(axis=0), 1, atol=1e-6)
        np.testing.assert_array_equal(np.sort(permutation), np.arange(4128))
        self.assertEqual(rotary.shape[0], 4128)
        with self.assertRaisesRegex(ValueError, "square grid"):
            graph_builder.vision_positions(48, 86, {**config, "num_position_embeddings": 3})

    def test_embedding_no_image_and_multiple_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "source", root / "output"
            source.mkdir()
            output.mkdir()
            ids = ops.parameter([1, -1], ov.Type.i64, name="input")
            ids.output(0).set_names({"input"})
            table = np.arange(32, dtype=np.float32).reshape(8, 4)
            embedding = ops.gather(ops.constant(table), ids, ops.constant(np.int64(0)))
            original = ov.Model([embedding], [ids])
            ov.serialize(original, source / "openvino_text_embeddings_model.xml")
            graph_builder.build_embedding(
                ov.Core(), source, output, {"text_config": {"hidden_size": 4}, "image_token_id": 7}
            )
            compiled = ov.Core().compile_model(output / "embedding.xml", "CPU")
            text = np.array([[1, 2]], np.int64)
            actual = compiled({"input_ids": text, "image_features": np.empty((0, 4), np.float32)})[0]
            np.testing.assert_array_equal(actual, table[text])
            for count in (1, 8):
                ids = np.array([[1] + [7] * count + [2]], np.int64)
                features = np.arange(count * 4, dtype=np.float32).reshape(count, 4) + 100
                actual = compiled({"input_ids": ids, "image_features": features})[0]
                np.testing.assert_array_equal(actual[0, 1:-1], features)
                np.testing.assert_array_equal(actual[0, [0, -1]], table[[1, 2]])

    def test_native_templates_and_configs(self):
        native = recipe.read_json(recipe.ROOT / "templates" / "genai_config.json")
        self.assertEqual(native["model"]["context_length"], 16384)
        self.assertEqual(recipe.VERSION, "0.0.5")
        self.assertEqual(native["search"]["chunk_size"], 1024)
        self.assertEqual(native["model"]["type"], "qwen3_5_moe")
        self.assertEqual(native["model"]["eos_token_id"], [248046, 248044])
        self.assertEqual(native["model"]["eos_token_id"], [248046, 248044])
        for role in recipe.ROLES:
            options = native["model"][role]["session_options"]
            self.assertEqual(options["session.disable_cpu_ep_fallback"], "1")
            provider_name = "OpenVINO" if role == "decoder" else "OpenVINOExecutionProvider"
            self.assertEqual(list(options["provider_options"][0]), [provider_name])
            provider = options["provider_options"][0][provider_name]
            self.assertEqual(provider["device_type"], "GPU")
            self.assertEqual(provider["enable_causallm"], "True" if role == "decoder" else "False")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model").mkdir()
            recipe.build_configs(root, recipe.ROOT / "templates")
            self.assertEqual(len(list(root.glob("Intel_*.json"))), 7)
            for path in root.glob("Intel_*.json"):
                outer = json.loads(path.read_text())
                inner = recipe.read_json(root / "model" / path.name)
                self.assertEqual(outer["SystemConfig"]["BaseDir"], "file://model")
                self.assertEqual(inner["SystemConfig"]["BaseDir"], "file://.")
                self.assertEqual(outer["Scenarios"], inner["Scenarios"])


if __name__ == "__main__":
    unittest.main()
