"""NumPy reference for the synthetic compare_projection test. Emits raw f32."""
import json
from pathlib import Path
import sys
import numpy as np

weights = {}
for path in Path(sys.argv[1]).glob("consolidated-*.safetensors"):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        for name, item in json.loads(f.read(size)).items():
            weights[name] = (path, size + 8, item)


def weight(name):
    path, start, meta = weights[name + ".weight"]
    assert meta["dtype"] == "BF16"
    raw = np.memmap(path, dtype="<u2", mode="r", shape=tuple(meta["shape"]),
                    offset=start + meta["data_offsets"][0])
    return (raw.astype(np.uint32) << 16).view(np.float32)


def rms(x, name):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * weight(name)


h, w = 4, 6
rows, cols = np.indices((h, w)).reshape(2, -1, 1)
freq = 10000 ** (-np.arange(64) / 64.)
angles = np.hstack([rows * freq[::2], cols * freq[1::2]])
rotation = np.exp(1j * angles).astype(np.complex64)


def rotate(x):
    pairs = x.reshape(-1, 16, 64, 2)
    z = (pairs[..., 0] + 1j * pairs[..., 1]) * rotation[:, None]
    return z.view(np.float32).transpose(1, 0, 2)


x = ((np.arange(h*w*588).reshape(-1, 588) * 37 % 127 - 63) / 64).astype(np.float32)
x = x @ weight("vision_encoder.patch_conv").reshape(2048, -1).T
x = rms(x, "vision_encoder.ln_pre")
for i in range(30):
    layer = f"vision_encoder.transformer.layers.{i}."
    a = rms(x, layer + "attention_norm")
    q, k, v = [a @ weight(layer + "attention.w" + t).T for t in "qkv"]
    s = rotate(q) @ rotate(k).transpose(0, 2, 1) / np.sqrt(np.float32(128))
    p = np.exp(s - s.max(-1, keepdims=True))
    y = (p / p.sum(-1, keepdims=True)) @ v.reshape(-1, 16, 128).transpose(1, 0, 2)
    x += y.transpose(1, 0, 2).reshape(-1, 2048) @ weight(layer + "attention.wo").T
    a = rms(x, layer + "ffn_norm")
    g, u = [a @ weight(layer + "feed_forward.w" + t).T for t in "13"]
    x += (g / (1 + np.exp(-g)) * u) @ weight(layer + "feed_forward.w2").T

x = rms(x, "pre_mm_projector_norm")
x = x.reshape(h//2, 2, w//2, 2, 2048).transpose(0, 2, 4, 1, 3).reshape(-1, 8192)
x = x @ weight("patch_merger.merging_layer").T
x = x @ weight("vision_language_adapter.w_in").T
x = .5 * x * (1 + np.tanh(.7978845608 * (x + .044715 * x**3)))
x = x @ weight("vision_language_adapter.w_out").T
sys.stdout.buffer.write(x.astype("<f4").tobytes())
