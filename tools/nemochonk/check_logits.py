"""Build first-token logits for the NC CUDA test. No prompts or model output logged.

Usage: OPENBLAS_NUM_THREADS=4 python check_logits.py MODEL_DIR reference.f32
The reference follows the checkpoint equations in float32, without runtime
MXFP8 rounding. It only handles BOS, where attention has a single value.
"""
import json
from pathlib import Path
import sys

import numpy as np


class Checkpoint:
    def __init__(self, root):
        self.tensors = {}
        for part in range(1, 5):
            path = root / f"consolidated-{part:05}-of-00004.safetensors"
            with path.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                entries = json.loads(f.read(size))
            for name, t in entries.items():
                if name != "__metadata__":
                    self.tensors[name] = (path, size+8+t["data_offsets"][0], t)

    def raw(self, name):
        path, start, t = self.tensors[name]
        dtype = {"BF16": "<u2", "F32": "<f4", "U8": "u1"}[t["dtype"]]
        return np.memmap(path, dtype=dtype, mode="r", offset=start, shape=tuple(t["shape"]))

    def __call__(self, name):
        w = self.raw(name)
        if w.dtype == np.uint16:
            return (w.astype(np.uint32) << 16).view(np.float32)
        return np.asarray(w)

    def expert(self, name, x):
        packed = self.raw(name)
        levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
        levels = np.concatenate([levels, -levels])
        weights = np.stack((levels[packed & 15], levels[packed >> 4]), axis=-1)
        exp = self.raw(name + "_scale").astype(np.int32) - 127
        w = np.ldexp(weights.reshape(*exp.shape, 32), exp[..., None])
        return w.reshape(len(packed), -1) @ x


def sigmoid(x):
    return 1/(1+np.exp(-x))


def rms(x):
    return x/np.sqrt((x*x).mean(axis=-1, keepdims=True) + 1e-5)


def activation(x):
    return (16*np.tanh(np.maximum(x, 0)/16))**2


def gdp(t, x):
    def conv(role, width):
        z = (t("w"+role+".weight") @ x)*t(role+"_conv1d.weight")[:, -1]
        return (z*sigmoid(z)).reshape(24, -1, width)

    def unit(z):
        return z/np.sqrt((z*z).sum(axis=-1, keepdims=True) + 1e-6)

    q = unit(conv("q", 128))[:, 0]
    k = unit(conv("k", 128))
    v = conv("v", 64)
    beta = sigmoid(t("w_beta.weight") @ x).reshape(24, 3)
    state = np.zeros((24, 64, 128), np.float32)
    for j in range(3):
        key = k[:, j]
        diff = v[:, j] - np.einsum("hvd,hd->hv", state, key)
        state += np.einsum("hv,hd,h->hvd", diff, key, beta[:, j])
    y = np.einsum("hvd,hd->hv", state, q).flatten()/np.sqrt(np.float32(128))
    gate = t("wo_gate.weight") @ x
    z = rms((y*gate*sigmoid(gate)).reshape(24, 64)).flatten()
    return t("wo.weight") @ (z*t("o_norm.weight"))


def moe(w, prefix, skip):
    def t(key):
        return w(prefix+key)
    scores = sigmoid(t("gate.weight") @ skip)
    ids = np.argsort(-(scores+t("router_biases")), kind="stable")[:10]
    coeff = 3.16*scores[ids]/scores[ids].sum()
    narrow = t("routed_expert_down_proj.weight") @ skip
    total = np.zeros_like(narrow)
    for i, alpha in zip(ids, coeff):
        name = prefix+f"experts.{i}."
        h = activation(w.expert(name+"w1.weight", narrow))
        total += alpha*w.expert(name+"w2.weight", h)
    normed = rms(total)*t("routed_expert_norm.weight")
    return t("routed_expert_up_proj.weight") @ normed


def bos(root, dest):
    w = Checkpoint(root)
    pattern = json.loads((root/"params.json").read_text())["hybrid_layer_pattern"]
    emb = (w.raw("tok_embeddings.weight")[1].astype(np.uint32) << 16).view(np.float32)
    streams = np.tile(emb, (3, 1))

    for i, role in enumerate(pattern):
        if role == "E":
            continue
        prefix = f"layers.{i}."
        routed = pattern[i+1:i+2] == "E"
        if routed:
            skip = rms(sigmoid(w(prefix+"shortcut_moe_reader.read_logit")) @ streams)
            skip *= w(prefix+"shortcut_moe_pre_norm.weight")
        for branch in ("attention", "ffn"):
            if branch == "attention" and role == "-":
                continue
            if branch == "ffn" and not routed and role != "-":
                continue
            conn = prefix + branch + "_connection."
            x = rms(sigmoid(w(conn+"reader.read_logit")) @ streams)
            x *= w(prefix + branch + "_norm.weight")
            if branch == "attention":
                def att(key):
                    return w(prefix+"attention."+key)
                if role == "M":
                    y = gdp(att, x)
                else:
                    y = att("wo.weight") @ np.tile(att("wv.weight") @ x, 16)
            else:
                name = prefix+("shared_experts." if routed else "ffn.ffn.")
                y = w(name+"w2.weight") @ activation(w(name+"w1.weight") @ x)
                if routed:
                    y += moe(w, prefix, skip)
            keep = 1-.1*sigmoid(-w(conn+"writer.discount.retention_logit"))
            write = 2*sigmoid(w(conn+"writer.write_logit"))
            streams = keep[:, None]*streams + write[:, None]*y

    x = rms(sigmoid(w("wide_residual_readout.read_logit")) @ streams)*w("norm.weight")
    out = w.raw("output.weight")
    with dest.open("xb") as file:
        for start in range(0, len(out), 4096):
            rows = (out[start:start+4096].astype(np.uint32) << 16).view(np.float32)
            logits = rows @ x
            assert np.isfinite(logits).all()
            logits.astype("<f4").tofile(file)


if __name__ == "__main__":
    bos(Path(sys.argv[1]), Path(sys.argv[2]))
