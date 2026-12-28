"""Run with GLSL_DIR pointing to the five supported upstream files."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mpv_models

from glsl_sr import CMP, FILES, identify

CLI = Path(__file__).with_name("glsl_sr.py")


class Conversion(unittest.TestCase):
    def invoke(self, *args, success=True):
        run = subprocess.run([sys.executable, "-S", CLI, *args],
                             capture_output=True, text=True, timeout=20)
        self.assertEqual(run.returncode, 0 if success else 2, run.stderr)
        return run.stderr

    def test_reject_unknown_and_preserve_output(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "unknown.glsl"
            source.write_text("//!HOOK LUMA")
            target = Path(temp) / "effect.hlsl"
            self.assertIn("Unknown shader", self.invoke(source, target, success=False))
            self.assertFalse(target.exists())
            target.write_text("keep")
            self.assertIn("already exists", self.invoke(source, target, success=False))
            self.assertEqual(target.read_text(), "keep")

    def test_mpv_staging(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "mpv"
            with patch.object(mpv_models, "load_shader", return_value=("s.glsl", b"", "")), \
                 patch.object(mpv_models, "compile_preset", side_effect=ValueError("failed")):
                with self.assertRaisesRegex(ValueError, "failed"):
                    mpv_models.build(out, None)
            self.assertFalse(out.exists())
            out.mkdir()
            with self.assertRaisesRegex(ValueError, "already exists"):
                mpv_models.build(out, None)

    @unittest.skipUnless(os.environ.get("GLSL_DIR"), "Set GLSL_DIR to the release files")
    def test_mpv_shader_identity(self):
        shaders = Path(os.environ["GLSL_DIR"])
        for name, (stem, _) in FILES.items():
            filename, original, code = mpv_models.load_shader(name, shaders)
            self.assertEqual(filename, stem + ".glsl")
            self.assertEqual(identify(original.decode()), (name, False, code))
            self.assertIn("only applies to Core ML", self.invoke(
                shaders / filename, shaders / "invalid.hlsl", "--mpv-calibration", success=False))
        with tempfile.TemporaryDirectory() as temp:
            other = (shaders / (FILES["ani4k"][0] + ".glsl")).read_bytes()
            (Path(temp) / (FILES["anisd"][0] + ".glsl")).write_bytes(other)
            with self.assertRaisesRegex(ValueError, "expected the standard"):
                mpv_models.load_shader("anisd", Path(temp))

    @unittest.skipUnless(sys.platform == "darwin" and os.environ.get("GLSL_DIR"),
                         "Requires macOS and the original shaders")
    def test_coreml_luma_range(self):
        try:
            from convert import ct, make_model, np
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        # A hard edge produces out-of-range predictions before the final clamp.
        luma = np.zeros((1, 1, 64, 64), dtype=np.float16)
        luma[:, :, :, 32:] = 1
        luma[:, :, :12, ::2] = 1
        for name, (stem, _) in FILES.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                src = Path(os.environ["GLSL_DIR"]) / (stem + ".glsl")
                _, _, code = identify(src.read_text(encoding="utf-8"))
                path = str(Path(temp) / "test.mlpackage")
                make_model(name, code, 64, 64).save(path)
                model = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
                out = model.predict({"luma": luma})["upscaled"]
                self.assertEqual(out.shape, (1, 1, 128, 128))
                if name == "fsrcnnx":
                    self.assertLess(out.min(), 0)
                    self.assertGreater(out.max(), 1)
                else:
                    self.assertEqual((out.min(), out.max()), (0, 1))

    @unittest.skipUnless(sys.platform == "darwin" and os.environ.get("GLSL_DIR"),
                         "Requires macOS and the original shaders")
    def test_mpv_calibration(self):
        try:
            from convert import ct, make_model, np
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        luma = np.full((1, 1, 64, 64), 0.75, dtype=np.float16)
        for name in FILES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                _, _, code = mpv_models.load_shader(name, Path(os.environ["GLSL_DIR"]))
                out = Path(temp) / "test.mlmodelc"
                mpv_models.compile_preset(name, code, 64, 64, out)
                calibrated = ct.models.CompiledMLModel(str(out), compute_units=ct.ComputeUnit.CPU_AND_NE)
                pkg = str(Path(temp) / "control.mlpackage")
                make_model(name, code, 64, 64).save(pkg)
                original = ct.models.MLModel(pkg, compute_units=ct.ComputeUnit.CPU_AND_NE)
                a = original.predict({"luma": luma})["upscaled"]
                b = calibrated.predict({"luma": luma})["upscaled"]
                self.assertLess(b.mean(dtype=np.float32), a.mean(dtype=np.float32))
                self.assertLess(np.abs(a - b).max(), 0.005)

    @unittest.skipUnless(os.environ.get("GLSL_DIR"), "Set GLSL_DIR to the release files")
    def test_release_inputs(self):
        shaders = Path(os.environ["GLSL_DIR"])
        with tempfile.TemporaryDirectory() as temp:
            for name, (stem, _) in FILES.items():
                source = shaders / (stem + ".glsl")
                self.assertEqual(identify(source.read_text(encoding="utf-8"))[:2], (name, False))
                self.assertIn("--width", self.invoke(source, Path(temp)/"a.mlpackage", success=False))
                if name not in CMP:
                    self.assertIn("ArtCNN", self.invoke(source, Path(temp)/"a.hlsl", success=False))
                    continue
                for suffix, count in [("", 51), ("_CMP", 8)]:
                    source = shaders / (stem + suffix + ".glsl")
                    out = Path(temp) / (source.stem + ".hlsl")
                    self.invoke(source, out)
                    text = out.read_text(encoding="utf-8")
                    self.assertEqual(text.count("//!PASS "), count)
                    self.assertEqual(text.count("MF4x4("), 2952)
                    self.assertIn("CC BY-NC", text)
                    self.assertNotRegex(text, r"texelFetch|_texOff|gl_LocalInvocationID|imageStore")
                    if suffix:
                        self.assertIn("clamp(int2(base)", text)


if __name__ == "__main__":
    unittest.main()
