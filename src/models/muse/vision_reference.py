"""Generate MUSE_VISION_REFERENCE via CPU PyTorch for a fixed 56x84 RGB grid."""
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors import safe_open

torch.set_num_threads(6)
root = Path(sys.argv[1])
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
files = {f: safe_open(root / f, framework="pt", device="cpu") for f in set(index.values())}
levels = [0., .5, 1., 1.5, 2., 3., 4., 6.]
lut = torch.tensor(levels + [-x for x in levels])


def tensor(name):
    return files[index[name]].get_tensor(name)


def linear(x, name):
    w = tensor(name + ".weight")
    bias = None
    if name + ".bias" in index:
        bias = tensor(name + ".bias").float()
    if name + ".weight_scale_inv" in index:
        scale = torch.exp2(tensor(name + ".weight_scale_inv").float() - 127.)
        w = w.float() * scale.repeat_interleave(32, dim=1)
    elif name + ".weight_scale" in index:
        codes = torch.stack((w % 16, w // 16), dim=-1).flatten(1)
        scale = tensor(name + ".weight_scale").float() * tensor(name + ".weight_scale_2")
        w = lut[codes.long()] * scale.repeat_interleave(16, dim=1)
    return F.linear(x, w.float(), bias)


def norm(x, name):
    return F.layer_norm(x, (1536,), tensor(name + ".weight").float(), tensor(name + ".bias").float())


tower = "model.vision_tower."
h, w = 4, 6
row, col = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
pos = torch.stack((col, row), -1).reshape(-1, 2).float() + 1
freq = (pos[:, :, None] * 10000 ** (-torch.arange(24) / 24)).flatten(1)[:, None, :]


def rotate(x):
    a, b = x.reshape(-1, 16, 96).chunk(2, dim=-1)
    return torch.cat((a * freq.cos() - b * freq.sin(), a * freq.sin() + b * freq.cos()), -1)


pixels = torch.arange(h*w*588).view(-1, 588).remainder(256).float() / 127.5 - 1
x = linear(pixels.repeat(1, 2), tower + "patch_embedder.patch_embedding")
table = tensor(tower + "patch_embedder.position_embedding_table.weight").float().T.reshape(1, 1536, 32, 32)
x += F.interpolate(table, (h, w), mode="bilinear", align_corners=False).flatten(2)[0].T
x = norm(x, tower + "ln_pre")
for i in range(50):
    layer = tower + f"layers.{i}."
    t = norm(x, layer + "norm1")
    q, k, v = [linear(t, layer + f"attn.{p}_proj") for p in "qkv"]
    # This grid fits into one local window, so every layer sees all patches.
    y = F.scaled_dot_product_attention(rotate(q).transpose(0, 1), rotate(k).transpose(0, 1),
                                       v.view(-1, 16, 96).transpose(0, 1))
    x = x + linear(y.transpose(0, 1).flatten(1), layer + "attn.proj")
    x = x + linear(F.gelu(linear(norm(x, layer + "norm2"), layer + "mlp.fc1")), layer + "mlp.fc2")
x = norm(x, tower + "ln_post").view(h//2, 2, w//2, 2, 1536).permute(0, 2, 4, 1, 3).reshape(-1, 6144)
for i in [1, 2]:
    x = F.gelu(linear(x, f"model.vision_adapter.fc{i}"))
linear(x, "model.vision_projection").numpy().tofile(sys.argv[2])
