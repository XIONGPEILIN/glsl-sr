"""Convert supported mpv luma shaders into MagpieFX or Apple Core ML models."""
import argparse
import hashlib
from pathlib import Path

FILES = {
    "fsrcnnx": ("FSRCNNX_x2_8-0-4-1", "1956612e0ac5927230b09c5a16f519dbf1302e21f20b61b1a8b2437e13308638"),
    "ani4k": ("Ani4Kv2_ArtCNN_C4F32_i2", "d7ed53c51e0aa63df30d00e3e2a87c2628552e1baeaaaf0b96f1dbbd96c3547e"),
    "anisd": ("AniSD_ArtCNN_C4F32_i4", "29e5b1dafa9cce8f8ecf82787c3119975e0af703e169400d7e4e4254b2d55afe"),
}


CMP = {
    "ani4k": "c811984b13d3c1904719edead3aba50b4cf5fee43b35c11ac5150aae73778be2",
    "anisd": "90b02651301008f71b4a97acc2feab017039891376758c32b4431eb70efedacc",
}


def identify(source):
    code = "\n".join(line.strip() for line in source.splitlines()
                     if line.strip() and not line.lstrip().startswith(("//!DESC", "//!WHEN"))
                     and (not line.lstrip().startswith("//") or line.lstrip().startswith("//!")))
    digest = hashlib.sha256(code.encode()).hexdigest()
    for name, (_, expected) in FILES.items():
        if digest == expected or digest == CMP.get(name):
            return name, digest != expected, code
    raise ValueError("Unknown shader or changed weights. See README for supported releases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="input .glsl")
    parser.add_argument("output", type=Path, help="new .hlsl, .mlpackage or .mlmodelc")
    parser.add_argument("--width", type=int, help="Core ML input tile width")
    parser.add_argument("--height", type=int, help="Core ML input tile height")
    parser.add_argument("--mpv-calibration", action="store_true",
                        help="Apply the measured mpv GLSL phase gains to the final Core ML layer")
    args = parser.parse_args()
    out = args.output
    try:
        if out.exists() or out.is_symlink():
            parser.error(f"Output already exists: {out}")
        source = args.source.read_text(encoding="utf-8")
        name, compute, code = identify(source)
        if out.suffix == ".hlsl":
            if args.mpv_calibration:
                parser.error("--mpv-calibration only applies to Core ML")
            if args.width is not None or args.height is not None:
                parser.error("Tile dimensions only apply to Core ML")
            if name not in CMP:
                parser.error("MagpieFX requires standard or CMP ArtCNN input")
            if source.count("//!DESC") != (8 if compute else 50):
                parser.error("Missing or extra ArtCNN pass descriptions")
            from port_artcnn import port_cmp, port_standard
            (port_cmp if compute else port_standard)(str(args.source), str(out.resolve()))
            return
        if out.suffix not in (".mlpackage", ".mlmodelc") or compute:
            parser.error("Core ML requires a standard shader and .mlpackage or .mlmodelc output")
        w, h = args.width, args.height
        if not w or not h or not (15 <= w <= 4096 and 15 <= h <= 2160):
            parser.error("Provide --width 15..4096 and --height 15..2160 for Core ML")
        from convert import make_model, ct
        model = make_model(name, code, h, w, mpv_calibration=args.mpv_calibration)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".mlpackage":
            model.save(str(out))
        else:
            import shutil
            import tempfile
            with tempfile.TemporaryDirectory() as scratch:
                package = str(Path(scratch) / "model.mlpackage")
                model.save(package)
                loaded = ct.models.MLModel(package, compute_units=ct.ComputeUnit.CPU_AND_NE)
                shutil.copytree(loaded.get_compiled_model_path(), out)
        print(out)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
