"""Generate NC layer 12 reference streams for the ignored nc_attention test.

Pass the first shard as argument. Set NC_SHARD to its path and NC_ATTENTION
to the absolute path of the resulting attention.bin when running the test.
"""
import json
import sys

import numpy as np


def matrix(file, index, offset, name):
    desc = index["layers.12." + name]
    assert desc["dtype"] == "BF16"
    file.seek(offset + desc["data_offsets"][0])
    data = np.fromfile(file, dtype="<u2", count=np.prod(desc["shape"]))
    return (data.astype("uint32") << 16).view("float32").reshape(desc["shape"]).astype("float64")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def main():
    with open(sys.argv[1], "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        index = json.loads(f.read(n))
        def tensor(name):
            return matrix(f, index, n + 8, name)

        q, k, v, o = [tensor(f"attention.w{key}.weight") for key in "qkvo"]
        read = sigmoid(tensor("attention_connection.reader.read_logit"))
        keep = 1 - 0.1 * sigmoid(-tensor("attention_connection.writer.discount.retention_logit"))
        write = 2 * sigmoid(tensor("attention_connection.writer.write_logit"))
        weight = tensor("attention_norm.weight")

    # Vary each residual channel. The last step attends to all 2048 keys.
    steps = [0, 1, 7, 8, 31, 255, 256, 2047]
    s = ((np.arange(9216)[None, :] * 29 + np.array(steps)[:, None] * 17) % 251 - 125) / 128
    s = s.reshape(-1, 3, 3072)
    x = read @ s
    x = x * weight / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5)
    qs = (x @ q.T).reshape(-1, 16, 256)
    keys = np.zeros((2048, 256))
    values = np.zeros_like(keys)
    keys[steps] = x @ k.T
    values[steps] = x @ v.T
    output = []
    for i, pos in enumerate(steps):
        scores = qs[i] @ keys[:pos+1].T / 16
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        y = o @ (probs @ values[:pos+1]).flatten()
        output.append(keep[:, None] * s[i] + write[:, None] * y)
    np.array(output, dtype="float32").tofile("attention.bin")


if __name__ == "__main__":
    main()
