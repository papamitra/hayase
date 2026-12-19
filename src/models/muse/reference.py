"""CPU-only reference for the fixed Muse smoke test. Use official NVFP4 files."""
from pathlib import Path
import json
import sys
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

root = Path(sys.argv[1])
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
files = {f: safe_open(root / f, framework="pt", device="cpu") for f in set(index.values())}
levels = [0, .5, 1, 1.5, 2, 3, 4, 6]
table = levels + [-x for x in levels]
lut = torch.tensor([[table[i % 16], table[i // 16]] for i in range(256)])


def get(key):
    return files[index[key]].get_tensor(key)


def weight(name, rows):
    packed = get(name + ".weight")[rows]
    scales = get(name + ".weight_scale")[rows].float() * get(name + ".weight_scale_2")
    return (lut[packed.long()].reshape(*scales.shape, 16) * scales.unsqueeze(-1)).flatten(-2)


def linear(x, name):
    count = get(name + ".weight").size(0)
    return torch.cat([F.linear(x, weight(name, slice(i, i + 512)))
                      for i in range(0, count, 512)], dim=-1)


def rms(x, name=None, eps=1e-5):
    w = get(name + ".weight").float() + 1 if name else None
    return F.rms_norm(x, (x.size(-1),), w, eps)


# See transformers/models/muse_glimmer/modeling_muse_glimmer.py.
torch.set_num_threads(4)
tokens = Tokenizer.from_file(str(root / "tokenizer.json"))
ids = [200000] + tokens.encode("The capital of Japan is", add_special_tokens=False).ids
assert ids == [200000, 954, 7963, 323, 11197, 373]
x = rms(weight("model.language_model.embed_tokens", ids))
angles = torch.outer(torch.arange(len(ids)), 500000. ** (-torch.arange(64) / 64))
angles = angles.repeat(1, 2).unsqueeze(0)


def rope(t):
    a, b = t.chunk(2, -1)
    return t * angles.cos() + torch.cat([-b, a], -1) * angles.sin()


for i in range(52):
    base = f"model.language_model.layers.{i}."
    z = rms(x, base + "input_layernorm")
    att = base + "self_attn."
    q, k, v = (linear(z, att + name + "_proj").view(len(ids), -1, 128).transpose(0, 1)
               for name in ("q", "k", "v"))
    q, k = rms(q) * 3.87, rms(k)
    if i % 4 != 3:
        q, k = rope(q), rope(k)
    a = F.scaled_dot_product_attention(q, k.repeat_interleave(16, 0),
                                       v.repeat_interleave(16, 0), is_causal=True)
    y = a.transpose(0, 1).reshape(len(ids), -1) * linear(z, att + "gate_proj").sigmoid()
    x += rms(linear(y, att + "o_proj"), base + "post_attention_layernorm", 1e-8)
    z = rms(x, base + "pre_feedforward_layernorm")
    y = F.silu(linear(z, base + "mlp.gate_proj")) * linear(z, base + "mlp.up_proj")
    x += rms(linear(y, base + "mlp.down_proj"), base + "post_feedforward_layernorm", 1e-8)
    if i % 8 == 0:
        print("layer", i, flush=True)

x = rms(x[-1:]) * get("model.language_model.norm.weight").float()
logits = 20 * torch.tanh(linear(x, "lm_head") * 0.19611613513818404 / 20)
logits.numpy().astype("<f4").tofile(sys.argv[2])
