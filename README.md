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

## Verification and provenance

Run `python -m unittest -v`. Set `GLSL_DIR` to a directory containing all five original shaders for the release tests. These check input recognition and HLSL structure. They do not run Direct3D.

The Windows converter comes from [ArtCNNPorter](https://github.com/XIONGPEILIN/Magpie/blob/f0a3077fa92a80c6ba44d3982fde2f07e471eba9/tools/ArtCNNPorter/port_artcnn.py), originally contributed in [Blinue/Magpie#1415](https://github.com/Blinue/Magpie/pull/1415). See [Magpie's license](LICENSE.Magpie). This version replaces machine-specific paths with the CLI and clamps CMP sampling at the source edge before channel packing. The Core ML exporter is maintained separately from the player.

Shader weights and generated artifacts are excluded. Retain the original attribution and check the source terms before sharing any converted model. The two ArtCNN inputs carry Sirosky's CC BY-NC 4.0 terms and separate architecture notices.
