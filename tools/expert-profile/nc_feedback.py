"""Pack NC block LDLQ coefficients, retaining exact float32 bits in layer order."""
import argparse
from pathlib import Path
import re
import struct


def pack(directory):
    source = Path(__file__).resolve().parents[2] / "src/models/nemochonk/gpu/decode.rs"
    pattern = re.search(r'const PATTERN: &\[u8\] = b"([^"]+)"', source.read_text())[1]
    out = bytearray()
    for layer, op in enumerate(pattern):
        if op != "M":
            continue
        data = (directory / f"{layer}.bin").read_bytes()
        if len(data) != 3072 * 64 * 4:
            raise ValueError(f"unexpected calibration size at layer {layer}")
        for row, (raw,) in enumerate(struct.iter_unpack("256s", data)):
            cut = (row % 64 + 1) * 4
            if any(raw[:cut]):
                raise ValueError(f"nonzero lower triangle at layer {layer}")
            out.extend(raw[cut:])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(pack(args.directory))
