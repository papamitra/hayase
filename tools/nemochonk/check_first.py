"""Build a NumPy reference for nc_recurrent_prefix from NC shard one.

Run with the shard path as argument, then set NC_SHARD to that path and
NC_REFERENCE to the resulting reference.bin when running the ignored test.
"""
import os, json, numpy as np, sys
p = sys.argv[1]
file = open(p, 'rb')
n = int.from_bytes(file.read(8), 'little')
index = json.loads(file.read(n))

def tensor(k):
    t = index[k]
    assert t['dtype'] == 'BF16'
    file.seek(8 + n + t['data_offsets'][0])
    a = np.fromfile(file, dtype='<u2', count=np.prod(t['shape'])).reshape(t['shape'])
    return (a.astype('uint32') << 16).view('float32').astype('float64')

def sig(x):
    return 1 / (1 + np.exp(-x))

def norm(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-05)

def unit(x):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-06)
states = {}
histories = {}
refs = []
for token in range(6):
    s = np.tile(((np.arange(3072) * 29 + token * 17) % 251 - 125) / 128, (3, 1))
    for i in range(3):
        p = f'layers.{i}.'
        kind = 'ffn' if i == 1 else 'attention'
        conn = p + kind + '_connection.'
        x = norm(sig(tensor(conn + 'reader.read_logit')) @ s) * tensor(p + kind + '_norm.weight')
        if i == 1:
            a = tensor(p + 'ffn.ffn.w1.weight') @ x
            result = tensor(p + 'ffn.ffn.w2.weight') @ (16 * np.maximum(0, np.tanh(a / 16))) ** 2
        else:

            def w(k):
                return tensor(p + 'attention.' + k)

            def proj(k):
                return w('w' + k + '.weight') @ x

            def conv(k):
                z = proj(k)
                h = histories.setdefault((i, k), np.zeros((len(z), 4)))
                h[:, :3] = h[:, 1:]
                h[:, 3] = z
                y = (h * w(k + '_conv1d.weight')).sum(axis=1)
                return y * sig(y)
            q = unit(conv('q').reshape(24, 128))
            k = unit(conv('k').reshape(24, 3, 128))
            v = conv('v').reshape(24, 3, 64)
            gate = proj('o_gate')
            b = sig(proj('_beta')).reshape(24, 3)
            dt = np.logaddexp(0, proj('_decay') + w('decay.dt_bias'))
            state = states.setdefault(i, np.zeros((24, 128, 64)))
            state *= np.exp(-dt * np.exp(w('decay.A_log')))[:, None, None]
            for j in range(3):
                key = k[:, j, :]
                e = v[:, j, :] - np.einsum('bh,bhd->bd', key, state)
                state += b[:, j, None, None] * key[:, :, None] * e[:, None, :]
            out = np.einsum('bh,bhd->bd', q, state).flatten() / np.sqrt(128)
            result = w('wo.weight') @ (norm((out * gate * sig(gate)).reshape(24, 64)).flatten() * w('o_norm.weight'))
        keep = 1 - 0.1 * sig(-tensor(conn + 'writer.discount.retention_logit'))
        s = keep[:, None] * s + 2 * sig(tensor(conn + 'writer.write_logit'))[:, None] * result
        refs.append(s.copy())
np.array(refs, dtype='float32').tofile('reference.bin')
