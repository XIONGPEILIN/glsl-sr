"""Build a new mpv preset directory from pinned shader releases or local copies."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from glsl_sr import FILES, identify

# Common movie widths plus small static inputs. Both dimensions include the halo.
SIZES = [(2340, 284), (1920, 284), (1280, 368), (960, 280), (720, 248),
         (640, 192), (480, 160), (320, 128), (224, 128)]
RELEASES = {
    "fsrcnnx": ("igv/FSRCNN-TensorFlow/releases/download/1.1",
                "e800dbc5c1c95185cc82216c597724533ff5f2880179f256eef600f03e8dc2ae"),
    "ani4k": ("Sirosky/Upscale-Hub/releases/download/Ani4k-v2-ArtCNN",
              "c92fabe5990edb0582bae020e1b1d4728bc1bb2e8bdc45f68d7f2c94f1b046ab"),
    "anisd": ("Sirosky/Upscale-Hub/releases/download/AniSD-ArtCNN",
              "7790bf1372250f9b429a198b8b603dd0b0b8a72edf7670003bb1df79fca3d46d"),
}


def load_shader(name, directory):
    filename = FILES[name][0] + ".glsl"
    if directory is None:
        release, expected = RELEASES[name]
        with urlopen(f"https://github.com/{release}/{filename}", timeout=30) as response:
            raw = response.read(2_000_000)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"{filename}: release content changed")
    else:
        raw = (directory / filename).read_bytes()
    shader = raw.decode("utf-8")
    kind, compute, code = identify(shader)
    if (kind, compute) != (name, False):
        raise ValueError(f"{filename}: expected the standard {name} shader")
    return filename, raw, code


def compile_preset(name, code, width, height, dest):
    from convert import ct, make_model, np
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        package = Path(scratch) / "model.mlpackage"
        make_model(name, code, height, width, mpv_calibration=True).save(str(package))
        model = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_AND_NE)
        x = np.full((1, 1, height, width), 0.5, dtype=np.float16)
        y = model.predict({"luma": x})["upscaled"]
        if y.shape != (1, 1, 2*height, 2*width) or not np.isfinite(y).all():
            raise ValueError(f"{name}: invalid prediction")
        shutil.copytree(model.get_compiled_model_path(), dest)


def build(output, directory):
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists: {output}")
    shaders = {name: load_shader(name, directory) for name in FILES}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "mpv"
        models = stage / "apple-sr" / "models"
        models.mkdir(parents=True)
        (stage / "shaders").mkdir()
        for filename, raw, _ in shaders.values():
            (stage / "shaders" / filename).write_bytes(raw)
        manifest = []
        for w, h in SIZES:
            for name, (_, _, code) in shaders.items():
                filename = f"{name}-{w}x{h}.mlmodelc"
                compile_preset(name, code, w, h, models / filename)
                manifest.append(filename)
                print(filename, flush=True)
        (models / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="Fetch three pinned GitHub releases")
    source.add_argument("--shaders", type=Path, help="Use three existing GLSL files offline")
    parser.add_argument("output", type=Path, help="New directory for shaders and apple-sr/models")
    args = parser.parse_args()
    try:
        build(args.output, args.shaders)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
