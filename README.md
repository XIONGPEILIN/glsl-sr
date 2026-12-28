# glsl-sr

Convert selected mpv super-resolution shaders to **MagpieFX HLSL** on Windows or **Core ML** on Apple Silicon. One Python command selects the backend by output extension. The original models are external inputs.

| Download | File stem | MagpieFX | Core ML |
| --- | --- | --- | --- |
| [Ani4Kv2](https://github.com/Sirosky/Upscale-Hub/releases/tag/Ani4k-v2-ArtCNN) | `Ani4Kv2_ArtCNN_C4F32_i2` | standard or `_CMP` | standard |
| [AniSD](https://github.com/Sirosky/Upscale-Hub/releases/tag/AniSD-ArtCNN) | `AniSD_ArtCNN_C4F32_i4` | standard or `_CMP` | standard |
| [FSRCNNX](https://github.com/igv/FSRCNN-TensorFlow/releases/tag/1.1) | `FSRCNNX_x2_8-0-4-1` | — | standard |

Use the original `.glsl` files. The converter checks the graph and weights against these versions, ignoring ordinary comment lines, descriptions and mpv's scaling thresholds. Keep pass descriptions for MagpieFX. Only these five inputs are supported. Output paths must be new.

## Windows · MagpieFX

Python 3.10+ with no third-party packages. Run from a checkout of this converter.

```powershell
python glsl_sr.py Ani4Kv2_ArtCNN_C4F32_i2.glsl Effects/ArtCNN/Ani4Kv2.hlsl
python glsl_sr.py AniSD_ArtCNN_C4F32_i4_CMP.glsl Effects/ArtCNN/AniSD-CMP.hlsl
```

Place the generated effect one directory below Magpie's Effects folder so `../StubDefs.hlsli` resolves in the source tree. Standard input uses 51 passes. The older CMP path uses 8 passes with 8×-wide intermediate textures. For inputs wider than 2048 pixels, use standard input to avoid exceeding a 16384-pixel texture limit. The maintained [Magpie effect](https://github.com/Blinue/Magpie/pull/1415) uses a different texture layout.

## Apple Silicon · Core ML

Tested with macOS, Python 3.11, coremltools 9.0 and NumPy 2.4.6. The FP16 model targets macOS 15+. The dimensions describe one input tile, including the seven-pixel border on each side. Compiled models are built locally.

```sh
python3 -m pip install coremltools==9.0 numpy==2.4.6
python3 glsl_sr.py Ani4Kv2_ArtCNN_C4F32_i2.glsl ani4k.mlmodelc --width 1920 --height 284
python3 glsl_sr.py FSRCNNX_x2_8-0-4-1.glsl fsrcnnx.mlpackage --width 1280 --height 368
```

The input is `luma` of shape [1, 1, H, W]. Output is `upscaled` of shape [1, 1, 2H, 2W]. An mpv build with the separate experimental `apple-sr` filter can use the compiled directory with `--vf=apple-sr=model=ani4k.mlmodelc`. Stock mpv does not include this filter.

### Build the three mpv presets

The [mpv Apple Core ML fork](https://github.com/XIONGPEILIN/mpv-apple-coreml/blob/apple-coreml/DOCS/apple-sr.md)
includes the filter, controls and setup instructions. Build a new configuration
directory on the target Mac with either command. The download mode checks the
release files byte for byte. Offline mode checks the graph and weights and
preserves the supplied files including their original attribution.

```sh
python3 mpv_models.py --download ./mpv-presets
python3 mpv_models.py --shaders ./originals ./offline-presets
```

The result contains three input shaders under `shaders/` plus 27 compiled models
and a manifest under `apple-sr/models/`. Each model must pass an inference
check before the directory is published. Existing directories are left alone.
To update a release, review the source changes and licensing, verify the
download digest in `mpv_models.py` and the graph digest in `glsl_sr.py`, then
recheck the calibration and run the release tests before replacing local files.

The presets enable `--mpv-calibration`. The single-model CLI leaves this off
by default and never applies it to MagpieFX. For a calibrated individual tile
run `python3 glsl_sr.py AniSD_ArtCNN_C4F32_i4.glsl anisd.mlmodelc --width 720 --height 248 --mpv-calibration`.

Calibration compensates for a small brightness bias measured against GLSL on
an Apple M6 with gpu-next and MoltenVK. A 320×320 synthetic luma chart has 256
constant 20×20 cells in row-major order. At each cell center, sample the four
output pixels from the original GLSL and uncalibrated Core ML paths. For each
pixel-shuffle phase, use source levels 16 through 235 and calculate
`sum(GLSL × CoreML) / sum(CoreML × CoreML)`. Multiply the final kernel and
bias for that phase before converting to FP16. This approximation changes
the exported weights. It adds no runtime layers. Other renderers and chips
may differ. ArtCNN clamps the final luma to 0–1. FSRCNNX preserves overshoot.

## Verification and provenance

Run `python -m unittest -v`. Set `GLSL_DIR` to a directory containing all five original shaders for the release tests. These check input recognition, output preservation and HLSL structure. On macOS with Core ML installed they also test range handling and the calibrated exports. They do not run Direct3D.

The Windows converter comes from [ArtCNNPorter](https://github.com/XIONGPEILIN/Magpie/blob/f0a3077fa92a80c6ba44d3982fde2f07e471eba9/tools/ArtCNNPorter/port_artcnn.py), originally contributed in [Blinue/Magpie#1415](https://github.com/Blinue/Magpie/pull/1415). See [Magpie's license](LICENSE.Magpie). This version replaces machine-specific paths with the CLI and clamps CMP sampling at the source edge before channel packing. The Core ML exporter is maintained separately from the player.

Shader weights and generated artifacts are excluded. Retain the original attribution and check the source terms before sharing any converted model. The two ArtCNN inputs carry Sirosky's CC BY-NC 4.0 terms and separate architecture notices.
