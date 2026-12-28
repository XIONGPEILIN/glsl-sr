"""Convert the three pinned mpv luma shaders to FP16 Core ML programs."""
import hashlib
from pathlib import Path
import re

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

ROOT = Path(__file__).resolve().parent
FILES = {
    "fsrcnnx": ("FSRCNNX_x2_8-0-4-1", "1956612e0ac5927230b09c5a16f519dbf1302e21f20b61b1a8b2437e13308638"),
    "ani4k": ("Ani4Kv2_ArtCNN_C4F32_i2", "d7ed53c51e0aa63df30d00e3e2a87c2628552e1baeaaaf0b96f1dbbd96c3547e"),
    "anisd": ("AniSD_ArtCNN_C4F32_i4", "29e5b1dafa9cce8f8ecf82787c3119975e0af703e169400d7e4e4254b2d55afe"),
}


def vector(values):
    return np.fromstring(values, sep=",", dtype=np.float32)


def extract(name):
    filename, digest = FILES[name]
    source = (ROOT.parent / "shaders" / (filename + ".glsl")).read_text()
    code = "\n".join(line.strip() for line in source.splitlines()
                     if line.strip() and not line.lstrip().startswith(("//!DESC", "//!WHEN"))
                     and (not line.lstrip().startswith("//") or line.lstrip().startswith("//!")))
    if hashlib.sha256(code.encode()).hexdigest() != digest:
        raise ValueError(f"Review changed graph before converting {filename}")
    blocks = code.split("//!HOOK LUMA")[1:-1]
    fsrcnn = name == "fsrcnnx"
    groups = 2 if fsrcnn else 8
    assert len(blocks) == groups * 6 + 1
    layers = []
    for layer in range(7):
        parts = blocks[layer * groups:(layer + 1) * groups]
        inputs = 1 if layer == 0 else groups * 4
        radius = 1
        if fsrcnn and layer == 0:
            radius = 2
        if fsrcnn and layer == 5:
            radius = 0
        size = radius * 2 + 1
        weight = np.zeros((len(parts) * 4, inputs, size, size), dtype=np.float32)
        bias, slopes = [], []
        for i, part in enumerate(parts):
            textures = re.findall(r"//!BIND (\w+)", part)
            if not fsrcnn and layer == 6:
                # Pairs of (skip, last layer) are summed before this convolution.
                textures = textures[1::2]
            bias.extend(vector(re.search(r"vec4 \w+ = vec4\(([^)]+)\)", part)[1]))
            coeff = re.search(r"\+ vec4\(([^)]+)\) \* min", part)
            if coeff:
                slopes.extend(vector(coeff[1]))
            terms = re.findall(r"\+= (?:mat4(?:x4)?|vec4)\(([^)]+)\) \* (.*?);", part)
            assert len(terms) == size * size * (1 if layer == 0 else groups)
            for values, operand in terms:
                texture = re.search(r"(\w+)_texOff", operand)[1]
                offset = re.search(r"vec2\((-?\d+),\s*(-?\d+)\)", operand)
                x, y = map(int, offset.groups()) if offset else (0, 0)
                channel = 4 * textures.index(texture)
                # GLSL matrix constructors enumerate columns, convolution uses OIHW.
                kernel = vector(values).reshape(-1, 4).T
                weight[i*4:i*4+4, channel:channel+kernel.shape[1], y+radius, x+radius] = kernel
        if fsrcnn and layer == 6:
            weight = weight[[0, 2, 1, 3]]
            bias = np.array(bias)[[0, 2, 1, 3]]
        layers.append((weight, np.array(bias), np.array(slopes)))
    return layers


def make_model(name, height, width):
    layers = extract(name)
    fsrcnn = name == "fsrcnnx"

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 1, height, width), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def network(luma):
        x = luma
        for i, (weight, bias, slopes) in enumerate(layers):
            radius = weight.shape[-1] // 2
            if radius:
                x = mb.pad(x=x, pad=[radius]*4, mode="replicate")
            x = mb.conv(x=x, weight=weight.astype(np.float16), bias=bias.astype(np.float16))
            if i == 0:
                features = x
            if i == 5:
                x = mb.add(x=x, y=features)
            if len(slopes):
                x = mb.prelu(x=x, alpha=slopes.astype(np.float16))
            elif not fsrcnn and 1 <= i <= 4:
                x = mb.relu(x=x)
        return mb.pixel_shuffle(x=x, upscale_factor=2, name="upscaled")

    return ct.convert(network, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      skip_model_load=True)


if __name__ == "__main__":
    import sys
    name, width, height, output = sys.argv[1:]
    make_model(name, int(height), int(width)).save(output)
